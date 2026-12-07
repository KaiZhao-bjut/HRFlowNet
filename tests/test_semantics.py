import math
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import numpy as np
import torch
from rdkit import Chem
from molgen.models.conditioning import ConditionBatch
from molgen.generation.reactions import ReactionConfig, execute_reaction
from molgen.generation.environment import HierarchicalChemicalEnv
from molgen.generation.state import Stage
from molgen.models.graph_encoder import MolGraphFeaturizer
from molgen.data.preparation.features import molecule_features
from molgen.generation.backward import make_backward_probability
from molgen.generation.config import SamplingConfig
from molgen.generation.distributions import CompactLogits, sample_compact
from molgen.training.assembly import ModelConfig
from molgen.scoring.service import MolecularReward
from molgen.scoring.transforms import RewardConfig


class SemanticsTests(unittest.TestCase):
    def test_supported_pb_modes(self):
        value = make_backward_probability("none").log_prob({"final_mols": [None, None]}, device="cpu")
        torch.testing.assert_close(value, torch.zeros(2))
        self.assertEqual(ModelConfig(pb_mode="uniform").pb_mode, "uniform")
        with self.assertRaises(ValueError):
            make_backward_probability("uniform")
        for mode in ("short_bias", "unknown"):
            with self.assertRaises(ValueError):
                make_backward_probability(mode)
            with self.assertRaises(ValueError):
                ModelConfig(pb_mode=mode)

    def test_integer_sampling_inputs_preserve_fractional_stage_parameters(self):
        integers = SamplingConfig(mol_temp_exploit=1, mol_eps_exploit=0, mixed_sampling=True, exploit_ratio=0)
        floats = SamplingConfig(mol_temp_exploit=1., mol_eps_exploit=0., mixed_sampling=True, exploit_ratio=0.)
        stages = [Stage.INITIAL_CLUSTER, Stage.REACTION, Stage.MOLECULE]
        temps, eps = integers.parameters_for(stages, 3, "cpu")
        expected_t, expected_e = floats.parameters_for(stages, 3, "cpu")
        torch.testing.assert_close(temps, expected_t)
        torch.testing.assert_close(eps, expected_e)
        torch.testing.assert_close(temps, torch.tensor([2., 1.5, 1.2]))
        torch.testing.assert_close(eps, torch.tensor([.5, .2, .1]))

    def test_compact_pf_uses_target_not_exploration_distribution(self):
        ids = [(12, 90)]
        logits = torch.tensor([0., math.log(3.)], requires_grad=True)
        target = CompactLogits([logits], ids)
        with patch("molgen.generation.distributions.torch.multinomial", return_value=torch.tensor([0])):
            actions, pf, behavior = sample_compact(target, target, torch.ones(1), torch.ones(1), torch.tensor([False]))
        self.assertEqual(actions.tolist(), [12])
        self.assertAlmostEqual(pf.item(), math.log(.25), places=6)
        self.assertAlmostEqual(behavior.item(), math.log(.5), places=6)
        pf.sum().backward()
        self.assertIsNotNone(logits.grad)

    def test_step_decay_keeps_original_beta_coupling(self):
        scorer = MolecularReward(RewardConfig(step_decay=.9))
        conditions = ConditionBatch(torch.ones(3, 1), torch.tensor([2., 2., 0.]))
        with patch("molgen.scoring.metrics.QED.qed", return_value=.8):
            result = scorer([Chem.MolFromSmiles("C")]*3, torch.tensor([1, 2, 5]), conditions)
        self.assertAlmostEqual(result.values[0, 0].item(), .8*.9, places=6)
        self.assertAlmostEqual(result.log_targets[1].item()-result.log_targets[0].item(), 2*math.log(.9), places=6)
        self.assertEqual(result.log_targets[2].item(), 0.)

    def test_failure_target_has_one_source(self):
        scorer = MolecularReward(RewardConfig(failure_log_reward=-42.))
        result = scorer([None], torch.tensor([0]), ConditionBatch(torch.ones(1, 1), torch.tensor([32.])))
        self.assertEqual(result.log_targets.tolist(), [-42.])
        self.assertTrue(result.failed_mask.item())

    def test_sbdd_both_properties_receive_length_decay(self):
        docking = SimpleNamespace(predict_details=lambda smiles, batch_id=None:
                                  [SimpleNamespace(status="success", score=-8., error=None)]*len(smiles))
        scorer = MolecularReward(RewardConfig(mode="sbdd", step_decay=.5), docking=docking)
        cond = ConditionBatch(torch.tensor([[.25, .75]]), torch.tensor([2.]))
        with patch("molgen.scoring.metrics.QED.qed", return_value=.6):
            result = scorer([Chem.MolFromSmiles("C")], torch.tensor([2]), cond)
        torch.testing.assert_close(result.values, torch.tensor([[.2, .15]]))
        self.assertAlmostEqual(result.log_targets.item(), 2*math.log(.25*.2+.75*.15), places=6)

    def test_conditions_reject_inconsistent_inputs(self):
        with self.assertRaises(ValueError):
            ConditionBatch(torch.tensor([[.2, .2]]), torch.ones(1))
        with self.assertRaises(ValueError):
            ConditionBatch(torch.ones(2, 1), torch.ones(1))
        weights = torch.ones(1, 1)
        condition = ConditionBatch(weights, torch.ones(1))
        weights.zero_()
        self.assertEqual(condition.weights.item(), 1.)

    def test_features_keep_original_stereo_inputs(self):
        left = molecule_features({"mol_id": "a", "SMILES": "C[C@H](F)Cl"})[2]
        right = molecule_features({"mol_id": "b", "SMILES": "C[C@@H](F)Cl"})[2]
        np.testing.assert_array_equal(left, right)
        self.assertEqual(MolGraphFeaturizer.edge_dim, 4)

    def test_product_selection_preserves_enumeration_order(self):
        def reaction(smiles):
            return SimpleNamespace(GetNumReactantTemplates=lambda: 1,
                RunReactants=lambda reactants, limit: tuple((Chem.MolFromSmiles(s),) for s in smiles)[:limit])
        reactants = (Chem.MolFromSmiles("C"),)
        for inputs in (["CO", "CN"], ["CN", "CO"], ["C"], ["CO", "CO", "CC"]):
            result = execute_reaction(reaction(inputs), reactants)
            self.assertEqual(result.status, "success")
            self.assertEqual(Chem.MolToSmiles(result.molecule), inputs[0])
        with patch("molgen.generation.reactions.refine_product", side_effect=[None, Chem.MolFromSmiles("CO")]) as refine:
            self.assertEqual(execute_reaction(reaction(["CN", "CO"]), reactants).status, "invalid_product")
            self.assertEqual(refine.call_count, 1)
        with self.assertRaises(TypeError):
            ReactionConfig(product_policy="first")
        with self.assertRaises(TypeError):
            ReactionConfig(reject_unchanged=False)


class BinaryMDPTests(unittest.TestCase):
    def test_both_orders_and_reaction_limit(self):
        from molgen.generation.reactions import ReactionResult
        for order in (1, 2):
            observed = []
            data = SimpleNamespace(n_bi_reactions=1, n_uni_templates=0, n_clusters=2,
                                   max_cluster_size=1, uni_template_indices=[])
            data.get_cluster_size = lambda cid: 1
            data.get_valid_clusters_for_bi_reaction = lambda bi: [1]
            data.get_matching_roles = lambda mol: [0]
            data.get_candidate_reactions = lambda roles: ({0}, [])
            data.get_bi_reaction_info = lambda bi: (0, order)
            data.get_cluster_member = lambda cid, pos: {"smiles": "C" if cid == 0 else "N", "role_id": 0}
            def react(first, second, tid):
                observed.append((Chem.MolToSmiles(first), Chem.MolToSmiles(second)))
                return ReactionResult(Chem.MolFromSmiles("CN"), "success")
            data.execute_reaction = react
            env = HierarchicalChemicalEnv(data, max_steps=1)
            state = env.reset((1,), min_reaction_steps=1)
            def advance(action):
                nonlocal state
                state = env.step(state, env.actions_from_tensor(torch.tensor([[action]])))
            advance(env.cluster_start)
            advance(env.mol_start)
            advance(env.bi_start)
            self.assertNotIn(env.exit_idx, state.legal_actions[0])
            advance(env.cluster_start+1)
            self.assertEqual(list(state.legal_actions[0]), [env.mol_start])
            advance(env.mol_start)
            self.assertEqual(observed, [("C", "N")] if order == 1 else [("N", "C")])
            self.assertEqual(state.reaction_steps.tolist(), [1])
            self.assertEqual(state.legal_actions[0], (env.exit_idx,))
            advance(env.exit_idx)
            self.assertFalse(state.is_sink.item())
            advance(env.exit_idx)
            self.assertEqual(state.terminal_reasons, ["max_steps"])


if __name__ == "__main__":
    unittest.main()
