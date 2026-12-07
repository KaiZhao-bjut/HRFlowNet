from dataclasses import replace
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch
import torch
from rdkit import Chem

from test_data_pipeline import build_tiny
from molgen.training.assembly import ModelConfig, create_model
from molgen.training.session import SamplingSession
from molgen.scoring.service import MolecularReward
from molgen.scoring.transforms import RewardConfig
from molgen.training.objective import check_and_clip_gradients
from molgen.storage.checkpoints import save_checkpoint, restore_checkpoint
from molgen.models.conditioning import ConditionBatch
from molgen.generation.reactions import ReactionResult
from molgen.generation.config import SamplingConfig


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.bundle = build_tiny(self.root)
        self.config = ModelConfig(max_reaction_steps=1, min_reaction_steps=1,
                                  hidden_dim=16, output_dim=8, num_layers=1, num_heads=2, dropout=0.)
        self.model = create_model(self.bundle, self.config)
        self.addCleanup(self.model.close)
        self.scorer = MolecularReward(RewardConfig())
        self.sampling = SamplingConfig(mol_eps_exploit=0, mol_temp_exploit=1)

    def make_session(self):
        session = SamplingSession.create(self.model, self.scorer, self.root/"run", sampling=self.sampling)
        self.addCleanup(session.close)
        return session

    def test_batch_alignment_and_environment_isolation(self):
        states = self.model.env.reset((3,), conditions=torch.ones(3, 2))
        states.errors = ["a", "b", "c"]
        self.assertEqual(states[torch.tensor([False, True, False])].errors, ["b"])
        self.assertEqual(states[1].tensor.shape, (1, 6))
        clone = states.clone()
        clone.errors[0] = "changed"
        self.assertEqual(states.errors[0], "a")
        states[[0, 2]] = states[[2, 0]]
        self.assertEqual(states.errors, ["c", "b", "a"])
        other = create_model(self.bundle, self.config)
        self.addCleanup(other.close)
        with self.assertRaises(ValueError):
            states.extend(other.env.reset((1,)))

    def test_two_gradient_batches_checkpoint_rng_and_semantic_rejection(self):
        session = self.make_session()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-4)
        conditions = ConditionBatch(torch.ones(2, 1), torch.ones(2))
        # Isolate optimizer/persistence checks from product-selection chemistry.
        with patch.object(self.model.env.dm, "execute_reaction",
                          return_value=ReactionResult(Chem.MolFromSmiles("CO"), "success")):
            for iteration in range(2):
                optimizer.zero_grad(set_to_none=True)
                trajectory = session.sample(iteration, 2, conditions=conditions)
                self.assertEqual(trajectory["reaction_step_counts"].tolist(), [1, 1])
                scored = session.score(trajectory)
                loss, metrics = session.loss(trajectory, scored)
                loss.backward()
                check_and_clip_gradients(self.model.parameters(), 10.)
                optimizer.step()
                self.model.ema_update()
                session.store.finish_batch(trajectory["persistence_receipt"], metrics=metrics)
        checkpoint = self.root/"checkpoint.pt"
        args = dict(model=self.model, optimizers={"all": optimizer}, schedulers={},
                    scorer=self.scorer, sampling=self.sampling)
        save_checkpoint(checkpoint, **args, iteration=1, completed_boundary=True)
        expected = torch.rand(4)
        self.assertEqual(restore_checkpoint(checkpoint, **args), 2)
        torch.testing.assert_close(torch.rand(4), expected)
        self.model.min_steps = 0
        with self.assertRaises(ValueError):
            restore_checkpoint(checkpoint, **args)

    def test_pb_failure_happens_after_sample_commit(self):
        session = self.make_session()
        with patch.object(self.model, "_compute_final_log_pb_sum", side_effect=RuntimeError("synthetic PB failure")):
            with self.assertRaisesRegex(RuntimeError, "synthetic PB"):
                session.sample(0, 2)
        self.assertEqual(session.store.db.execute("SELECT COUNT(*) FROM samples").fetchone()[0], 2)
        self.assertEqual(session.store.db.execute("SELECT phase FROM batches").fetchone()[0], "failed")
        records = session.store.db.execute("SELECT action_records FROM samples").fetchall()
        self.assertTrue(all(json.loads(row[0]) for row in records))

    def test_same_encoded_beta_does_not_hide_different_reward_beta(self):
        session = self.make_session()
        first = ConditionBatch(torch.ones(2, 1), torch.full((2,), 16.), (16., 64.))
        other = ConditionBatch(torch.ones(2, 1), torch.full((2,), 32.), (32., 128.))
        trajectory = session.sample(0, 2, conditions=first)
        scored = self.scorer(trajectory["final_mols"], trajectory["reaction_step_counts"], other,
                             batch_id=trajectory["persistence_receipt"])
        torch.testing.assert_close(scored.condition_input, first.policy_input)
        with self.assertRaises(ValueError):
            session.loss(trajectory, scored)

    def test_ema_shares_dataset_service(self):
        ema = create_model(self.bundle, replace(self.config, sampling_tau=.9))
        self.addCleanup(ema.close)
        self.assertIs(ema.policy.dm, ema.sampling_policy.dm)
        for name in ema.policy.DATA_BUFFERS:
            self.assertIs(getattr(ema.policy, name), getattr(ema.sampling_policy, name))

    def test_failed_unary_and_atomic_action_refresh(self):
        env = self.model.env
        state = env.reset((1,), min_reaction_steps=1)
        def advance(action):
            nonlocal state
            state = env.step(state, env.actions_from_tensor(torch.tensor([[action]])))
        with self.assertRaises(ValueError):
            advance(env.exit_idx)
        advance(env.cluster_start)
        advance(env.mol_start)
        advance(env.exit_idx)  # deterministic Stage 0 -> Stage 2
        self.assertIn(env.uni_start, state.legal_actions[0])
        with self.assertRaises(ValueError):
            advance(env.exit_idx)
        with patch.object(env.dm, "execute_reaction", return_value=ReactionResult(None, "no_product", "synthetic")):
            advance(env.uni_start)
        self.assertIsNotNone(state.mols[0])
        self.assertEqual(state.reaction_steps.tolist(), [0])
        self.assertEqual(state.terminal_reasons, ["reaction_failed"])
        from molgen.storage.results import ResultStore
        with ResultStore(self.root/"failed_unary", metadata={"synthetic": True}) as store:
            receipt = store.record_sampled(0, [dict(smiles=Chem.MolToSmiles(state.mols[0]),
                reaction_count=0, terminal_reason=state.terminal_reasons[0], error=state.errors[0])])
            saved = store.db.execute("SELECT smiles,terminal_reason,generation_error FROM samples WHERE batch=?",
                                     (receipt,)).fetchone()
            self.assertIsNotNone(saved[0])
            self.assertEqual(saved[1], "reaction_failed")
            self.assertIn("synthetic", saved[2])

    def test_zero_maximum_preserves_initial_block_and_trace(self):
        model = create_model(self.bundle, replace(self.config, max_reaction_steps=0, min_reaction_steps=0))
        self.addCleanup(model.close)
        result = model.sample_trajectories(2)
        self.assertEqual(result["reaction_step_counts"].tolist(), [0, 0])
        self.assertEqual(result["terminal_reasons"], ["max_steps", "max_steps"])
        for mol, records in zip(result["final_mols"], result["action_records"]):
            self.assertIsNotNone(mol)
            self.assertEqual([r["kind"] for r in records], ["select_cluster", "initial_block", "internal_jump", "stop"])
            self.assertIn("mol_id", records[1]["member"])

    def test_soft_minimum_dead_end_keeps_original_molecule(self):
        env = self.model.env
        state = env.reset((1,), min_reaction_steps=1)
        state = env.step(state, env.actions_from_tensor(torch.tensor([[env.cluster_start]])))
        with patch.object(env.dm, "get_candidate_reactions", return_value=(set(), [])):
            env.clear_cache()
            state = env.step(state, env.actions_from_tensor(torch.tensor([[env.mol_start]])))
            state = env.step(state, env.actions_from_tensor(torch.tensor([[env.exit_idx]])))
            state = env.step(state, env.actions_from_tensor(torch.tensor([[env.exit_idx]])))
        self.assertIsNotNone(state.mols[0])
        self.assertEqual(state.reaction_steps.tolist(), [0])
        self.assertEqual(state.terminal_reasons, ["below_minimum"])

    def test_eval_then_training_reaches_key_encoder(self):
        env = self.model.env
        condition = ConditionBatch.default(1, 1, self.model.device).policy_input
        states = env.reset((1,), conditions=condition)
        states = env.step(states, env.actions_from_tensor(torch.tensor([[env.cluster_start]])))
        self.model.policy.eval()
        with torch.no_grad():
            self.model.policy(states, cond=condition)
        self.model.policy.train()
        self.model.policy.zero_grad(set_to_none=True)
        self.model.policy(states, cond=condition).rows[0].sum().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                            for p in self.model.policy.struct_encoder.parameters()))


class CheckpointPublicationTests(unittest.TestCase):
    def test_failed_write_and_pointer_publication_preserve_recovery(self):
        from types import SimpleNamespace
        from molgen.storage.checkpoints import checkpoint_reference, prune_checkpoints
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = (root/"checkpoints"/f"iteration-{i:08d}.pt" for i in (1, 2))
            parameter = torch.nn.Parameter(torch.tensor([1.]))
            model = SimpleNamespace(state_dict=lambda: {"parameter": parameter.detach().clone()},
                                    load_state_dict=lambda value: parameter.data.copy_(value["parameter"]))
            optimizer = torch.optim.Adam([parameter])
            args = dict(model=model, optimizers={"policy": optimizer}, schedulers={}, scorer=None, sampling=None)
            with patch("molgen.storage.checkpoints.make_run_configuration", return_value={"test": 1}):
                save_checkpoint(first, **args, iteration=0, completed_boundary=True)
                with patch("torch.save", side_effect=OSError("disk full")):
                    with self.assertRaises(OSError):
                        save_checkpoint(second, **args, iteration=1, completed_boundary=True)
                self.assertEqual(checkpoint_reference(root)[0], first)
                with patch("molgen.storage.checkpoints.write_json", side_effect=OSError("pointer failed")):
                    with self.assertRaises(OSError):
                        save_checkpoint(second, **args, iteration=1, completed_boundary=True)
                self.assertTrue(second.is_file())  # complete but uncommitted orphan
                path, _ = checkpoint_reference(root)
                self.assertEqual(restore_checkpoint(path, **args), 1)
                prune_checkpoints(path.parent, path)
                self.assertFalse(second.exists())
                save_checkpoint(second, **args, iteration=1, completed_boundary=True)
                self.assertFalse(first.exists())
                self.assertEqual(checkpoint_reference(root)[0], second)
                self.assertEqual(len(list(second.parent.glob("iteration-*.pt"))), 1)

    def test_interruption_after_pointer_commit_keeps_new_checkpoint(self):
        from types import SimpleNamespace
        from molgen.storage.checkpoints import checkpoint_reference, prune_checkpoints
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = dict(model=SimpleNamespace(state_dict=lambda: {}), optimizers={}, schedulers={},
                        scorer=None, sampling=None, completed_boundary=True)
            with patch("molgen.storage.checkpoints.make_run_configuration", return_value={}):
                save_checkpoint(root/"checkpoints/iteration-00000001.pt", **args, iteration=0)
                with patch("molgen.storage.checkpoints.prune_checkpoints", side_effect=KeyboardInterrupt):
                    with self.assertRaises(KeyboardInterrupt):
                        save_checkpoint(root/"checkpoints/iteration-00000002.pt", **args, iteration=1)
                path, pointer = checkpoint_reference(root)
                self.assertEqual(pointer["iteration"], 1)
                prune_checkpoints(path.parent, path)
                self.assertEqual(len(list(path.parent.glob("iteration-*.pt"))), 1)


if __name__ == "__main__":
    unittest.main()
