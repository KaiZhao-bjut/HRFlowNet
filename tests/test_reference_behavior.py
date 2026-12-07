"""Runs selected frozen definitions without executing their original package entry points."""
import contextlib
import io
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, MACCSkeys, QED, BondType, ChiralType
from torch_geometric.data import Data
from molgen.models.graph_encoder import MolGraphFeaturizer, QueryTower
from molgen.models.feature_encoder import KeyTower
from molgen.models.policy import HierarchicalPolicyModule
from molgen.models.conditioning import ConditionBatch
from molgen.generation.environment import HierarchicalChemicalEnv
from molgen.generation.state import Stage
from molgen.generation.reactions import ReactionConfig, ReactionResult, execute_reaction
from molgen.generation.config import SamplingConfig
from molgen.generation.distributions import CompactLogits, sample_compact
from molgen.data.preparation.features import molecule_features
from molgen.scoring.raw import MolecularScorer
from molgen.scoring.transforms import RewardConfig, RewardTransform
from molgen.training.objective import trajectory_balance_loss


REFERENCES = json.loads(Path(__file__).with_name("reference_behavior.json").read_text(encoding="utf-8"))["references"]


def reference(*names, **extra):
    namespace = dict(globals(), **extra)
    for name in names:
        entry = REFERENCES[name]
        exec(compile("from __future__ import annotations\n" + entry["source"],
                     "original/" + entry["file"], "exec"), namespace)
    return namespace


def data_fixture():
    data = SimpleNamespace(n_bi_reactions=1, n_uni_templates=1, n_clusters=2,
                           max_cluster_size=2, uni_template_indices=[1], fp_dim=12,
                           template_fp_dim=12, cluster_feat_dim=12, bi_reaction_feat_dim=24)
    data.bi_reaction_feats = torch.randn(1, 24)
    data.uni_template_r1_feats = torch.randn(1, 12)
    data.uni_template_prod_feats = torch.randn(1, 12)
    data.cluster_feats = torch.randn(2, 12)
    members = [["C", "CC"], ["N", "O"]]
    features = [torch.randn(2, 12), torch.randn(2, 12)]
    data.get_cluster_size = lambda cid: 2
    data.get_valid_clusters_for_bi_reaction = lambda bi: [1]
    data.get_matching_roles = lambda mol: [0]
    data.get_candidate_reactions = lambda roles: ({0}, [0])
    data.get_bi_reaction_info = lambda bi: (0, 1)
    data.get_cluster_data = lambda cid: (members[cid], features[cid])
    data.get_cluster_member = lambda cid, pos: {"smiles": members[cid][pos], "role_id": 0}
    data.execute_reaction = lambda *a, **k: ReactionResult(Chem.MolFromSmiles("CN"), "success")
    data.run_reaction = lambda *a, **k: data.execute_reaction(*a, **k).molecule
    return data


def old_state(state):
    return SimpleNamespace(tensor=state.tensor.clone(), mols=list(state.mols), stage=state.stage,
                           selected_template=state.selected_template, selected_order=state.selected_order,
                           selected_cluster=state.selected_cluster, bi_idx=state.bi_idx)


class ReferenceBehaviorTests(unittest.TestCase):
    def test_product_and_cleanup_match_reference(self):
        original = reference("fast_refine", "fast_reaction")
        # Different candidates, an unchanged product, a coproduct, wildcard,
        # radicals/map labels, and an unsanitizable first enumeration.
        for groups in ((("CO",), ("CN",)), (("CN",), ("CO",)), (("C",),),
                       (("CO", "O"),), (("C*",),), (("[CH]C",),),
                       (("[CH3:7]O",),), (("[CH5]",), ("CO",))):
            with self.subTest(groups=groups):
                def products(reactants, cap):
                    return tuple(tuple(Chem.MolFromSmiles(s, sanitize=False) for s in group)
                                 for group in groups[:cap])
                reaction = SimpleNamespace(GetNumReactantTemplates=lambda: 1, RunReactants=products)
                manager = SimpleNamespace(n_templates=1, templates=[reaction])
                manager._refine_product = MethodType(original["_refine_product"], manager)
                expected = original["run_reaction"](manager, Chem.MolFromSmiles("C"), None, 0, True)
                actual = execute_reaction(reaction, (Chem.MolFromSmiles("C"),),
                                          ReactionConfig()).molecule
                smiles = lambda mol: Chem.MolToSmiles(mol) if mol is not None else None
                self.assertEqual(smiles(actual), smiles(expected))

    def test_features_and_graph_match_original(self):
        compute = reference("features")["compute_single_molecule"]
        graph = reference("graph_features")["MolGraphFeaturizer"]
        for smi in ("CCO", "c1ccccc1", "C[C@H](F)Cl", "C[C@@H](F)Cl", "F/C=C/F", "F/C=C\\F"):
            expected = np.concatenate(compute(smi)).astype(np.float32)
            np.testing.assert_array_equal(molecule_features({"mol_id": "x", "SMILES": smi})[2], expected)
            mol = Chem.MolFromSmiles(smi)
            old, new = graph.mol_to_graph(mol), MolGraphFeaturizer.mol_to_graph(mol)
            for name in ("x", "edge_index", "edge_attr"):
                torch.testing.assert_close(getattr(new, name), getattr(old, name), rtol=0, atol=0)

    def test_masks_and_transitions_match_original(self):
        data = data_fixture()
        env = HierarchicalChemicalEnv(data, max_steps=2)
        old = reference("masks", "step", ReactionStates=lambda **kwargs: SimpleNamespace(**kwargs))
        proxy = SimpleNamespace(**vars(env))
        proxy._get_roles_cached = data.get_matching_roles
        proxy._get_candidates_cached = data.get_candidate_reactions
        proxy._get_uni_locals_for_mol = lambda mol: data.get_candidate_reactions([0])[1]
        proxy._bi_partner_cluster_sets = [set([1])]
        for minimum in (0, 1):
            for unary in (False, True):
                state = env.reset((1,), min_reaction_steps=minimum)
                route = [env.cluster_start, env.mol_start, env.bi_start, env.cluster_start+1,
                         env.uni_start if unary else env.mol_start,
                         env.bi_start, env.cluster_start+1, env.mol_start, env.exit_idx, env.exit_idx]
                for action in route:
                    previous = old_state(state)
                    old["update_masks"](proxy, previous, minimum, state.reaction_steps)
                    # Original Gfn_model forces Stage 2 exit at the cap, after masks.
                    if state.stage.item() == Stage.MOLECULE and state.reaction_steps.item() >= env.max_steps:
                        previous.forward_masks[:] = False
                        previous.forward_masks[:, env.exit_idx] = True
                    torch.testing.assert_close(state.forward_masks, previous.forward_masks)
                    actions = env.actions_from_tensor(torch.tensor([[action]]))
                    expected = old["step"](proxy, previous, actions)
                    state = env.step(state, actions)
                    torch.testing.assert_close(state.tensor[:, :5], expected.tensor[:, :5])
                    # Selecting the initial cluster does not yet create a molecule.
                    # Compare missing molecules explicitly; never drop empty entries.
                    self.assertEqual([Chem.MolToSmiles(m) if m is not None else None for m in state.mols],
                                     [Chem.MolToSmiles(m) if m is not None else None for m in expected.mols],
                                     msg=f"Molecule mismatch after action {action}")
                self.assertEqual(state.reaction_steps.tolist(), [2])
                self.assertEqual(state.terminal_reasons, ["max_steps"])

    def test_policy_logits_and_gradients_match_original_without_dropout(self):
        torch.manual_seed(17)
        data = data_fixture()
        env = HierarchicalChemicalEnv(data, max_steps=2)
        state = env.reset((5,), min_reaction_steps=0)
        state.tensor[:] = torch.tensor([[-1,-1,-1,-1,-1,0], [0,-1,-1,-1,-1,0],
                                        [1,0,1,-1,0,0], [2,0,1,1,0,0], [2,-1,-1,-1,-1,0]])
        state.mols = [None] + [Chem.MolFromSmiles("C")]*4
        state.initial_role_ids = [-1, 0, 0, 0, 0]
        env.update_masks(state)
        kwargs = dict(hidden_dim=16, output_dim=8, num_layers=1, num_heads=2, dropout=0., cond_dim=2)
        current = HierarchicalPolicyModule(data, **kwargs)
        original_type = reference("film", "dot", "policy")["HierarchicalPolicyModule"]
        original = original_type(data, **kwargs)
        current_parameters, original_parameters = dict(current.named_parameters()), dict(original.named_parameters())
        self.assertEqual(set(current_parameters), set(original_parameters))
        with torch.no_grad():
            for name, parameter in current_parameters.items():
                original_parameters[name].copy_(parameter)
        condition = torch.ones(5, 2)
        compact, dense = current(state, condition), original(state, condition)
        old_loss, new_loss = 0., 0.
        for i, ids in enumerate(compact.action_ids):
            expected = dense[i, list(ids)]
            torch.testing.assert_close(compact.rows[i], expected, rtol=1e-5, atol=1e-5)
            old_loss = old_loss + torch.log_softmax(expected, -1)[0]
            new_loss = new_loss + torch.log_softmax(compact.rows[i], -1)[0]
        old_loss.backward()
        new_loss.backward()
        for name, parameter in current_parameters.items():
            expected = original_parameters[name].grad
            if expected is not None:
                self.assertIsNotNone(parameter.grad, name)
                torch.testing.assert_close(parameter.grad, expected, rtol=2e-4, atol=2e-5, msg=name)

    def test_partner_exploration_and_pf_floor_match_original(self):
        cfg = SamplingConfig(mixed_sampling=True, exploit_ratio=0,
                             cluster_temp_explore=2., mol_temp_explore=1.2)
        temps, eps = cfg.parameters_for([Stage.INITIAL_CLUSTER, Stage.PARTNER_CLUSTER, Stage.MOLECULE], 3, "cpu")
        torch.testing.assert_close(temps, torch.tensor([2., 1.2, 1.2]))
        torch.testing.assert_close(eps, torch.tensor([.5, .1, .1]))
        row = torch.tensor([-100., 0.], requires_grad=True)
        logits = CompactLogits([row], [(0, 1)])
        with patch("molgen.generation.distributions.torch.multinomial", return_value=torch.tensor([0])):
            _, pf, _ = sample_compact(logits, logits, torch.ones(1), torch.ones(1), torch.tensor([False]))
        self.assertEqual(pf.item(), -80.)

    def test_valid_rewards_and_tb_match_original(self):
        old = reference("reward_sbdd", "tb")
        engine = SimpleNamespace(predict_batch=lambda smiles: [-8., -6.],
            predict_details=lambda smiles, batch_id=None:
                [SimpleNamespace(score=s, status="success", error=None) for s in [-8., -6.]])
        mols = [Chem.MolFromSmiles("CCO"), Chem.MolFromSmiles("CCN")]
        weights, beta, counts = torch.tensor([[.2,.8],[.7,.3]]), torch.tensor([16.,64.]), torch.tensor([1,3])
        expected = old["compute_sbdd_reward"](mols, engine, "cpu", weights, 2,
                                               reaction_step_counts=counts, step_decay=.8)
        scored = RewardTransform(RewardConfig(mode="sbdd", step_decay=.8))(
            MolecularScorer(docking=engine)(mols), counts, ConditionBatch(weights, beta))
        torch.testing.assert_close(scored.values, expected)
        pf, z, pb = [torch.tensor([-2.,-3.])], torch.ones(2), torch.zeros(2)
        with contextlib.redirect_stdout(io.StringIO()):
            expected_loss, _ = old["compute_tb_loss"](pf, expected, z, beta, weights, log_pb_sum=pb)
        loss, _ = trajectory_balance_loss(pf, scored, z, log_pb_sum=pb)
        torch.testing.assert_close(loss, expected_loss)


if __name__ == "__main__":
    unittest.main()
