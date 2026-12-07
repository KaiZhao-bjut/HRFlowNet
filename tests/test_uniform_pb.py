"""PB -> sample persistence -> TB gradient -> checkpoint integration, CPU only."""
from dataclasses import replace
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from rdkit import Chem

from molgen.config import DEFAULTS, merge, validate_config
from molgen.data.preparation.config import PreparationConfig
from molgen.data.preparation.pipeline import run
from molgen.generation.backward import make_backward_probability
from molgen.generation.config import SamplingConfig
from molgen.models.conditioning import ConditionBatch
from molgen.scoring.service import MolecularReward
from molgen.scoring.transforms import RewardConfig
from molgen.storage.checkpoints import save_checkpoint, restore_checkpoint
from molgen.training.assembly import ModelConfig, create_model
from molgen.training.session import SamplingSession


class UniformPBTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.csv, self.templates = self.root/"blocks.csv", self.root/"templates.txt"
        self.csv.write_text("mol_id,SMILES\n0,C\n1,O\n", encoding="utf-8")
        self.templates.write_text("[C:1].[O:2]>>[C:1][O:2]\n[O:1].[C:2]>>[O:1][C:2]\n", encoding="utf-8")
        self.dm = SimpleNamespace(paths={"mol_csv": self.csv, "template_txt": self.templates})

    def test_exact_log_count_alignment_empty_fallback_and_none_bypass(self):
        pb = make_backward_probability("uniform", data_manager=self.dm, max_reaction_steps=2)
        self.addCleanup(pb.close)
        trajectory = {"final_mols": [Chem.MolFromSmiles(s) if s else None for s in ["CO", None, "C", "N", "CO"]],
                      "reaction_step_counts": torch.tensor([1, 0, 0, 1, 2])}
        torch.testing.assert_close(pb.log_prob(trajectory, device="cpu"),
                                   torch.tensor([-math.log(2), 0., 0., 0., -math.log(2)]))
        with patch("molgen.generation.reverse_dfs.ReverseRouteCounter", side_effect=AssertionError("DFS in none mode")):
            none = make_backward_probability("none", data_manager=object())
            torch.testing.assert_close(none.log_prob(trajectory, device="cpu"), torch.zeros(5))
            none.close()

    def test_configuration_validation(self):
        config = merge(DEFAULTS, {"data_root": "bundle", "run_dir": "run", "model": {"pb_mode": "uniform", "pb_workers": 2}})
        self.assertEqual(validate_config(config)["model"]["pb_workers"], 2)
        for field, value in (("pb_workers", 0), ("pb_workers", True), ("pb_cache_size", -1), ("pb_mode", "short_bias")):
            with self.subTest(field=field, value=value):
                with self.assertRaises(ValueError):
                    validate_config(merge(config, {"model": {field: value}}))
                with self.assertRaises(ValueError):
                    ModelConfig(**{field: value})

    def test_real_sampling_two_updates_and_checkpoint_rejects_pb_switch(self):
        torch.manual_seed(7)
        bundle = self.root/"bundle"
        run(PreparationConfig(self.csv, self.templates, bundle, workers=1, max_cluster_size=10))
        cfg = ModelConfig(pb_mode="uniform", max_reaction_steps=1, min_reaction_steps=1,
                          hidden_dim=16, output_dim=8, num_layers=1, num_heads=2, dropout=0.)
        model = create_model(bundle, cfg)
        self.addCleanup(model.close)
        scorer, sampling = MolecularReward(RewardConfig()), SamplingConfig()
        session = SamplingSession.create(model, scorer, self.root/"run", sampling=sampling)
        self.addCleanup(session.close)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        conditions = ConditionBatch(torch.ones(8, 1), torch.ones(8))
        for iteration in range(2):
            optimizer.zero_grad(set_to_none=True)
            trajectory = session.sample(iteration, 8, conditions=conditions)
            self.assertEqual(trajectory["reaction_step_counts"].tolist(), [1]*8)
            self.assertEqual([Chem.MolToSmiles(m) for m in trajectory["final_mols"]], ["CO"]*8)
            torch.testing.assert_close(trajectory["log_pb_sum"], torch.full((8,), -math.log(2)))
            scored = session.score(trajectory)
            loss, metrics = session.loss(trajectory, scored)
            pf = torch.stack(trajectory["log_pf"]).sum(0)
            residual = model.logZ_model(conditions)+pf-trajectory["log_pb_sum"]-scored.log_targets
            torch.testing.assert_close(loss, residual.square().mean())
            loss.backward()
            self.assertTrue(any(p.grad is not None and bool(p.grad.abs().sum()) for p in model.policy.parameters()))
            self.assertTrue(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()))
            optimizer.step()
            session.store.finish_batch(trajectory["persistence_receipt"], metrics=metrics)
        args = dict(model=model, optimizers={"all": optimizer}, schedulers={}, scorer=scorer, sampling=sampling)
        checkpoint = self.root/"uniform.pt"
        save_checkpoint(checkpoint, iteration=1, completed_boundary=True, **args)
        self.assertEqual(restore_checkpoint(checkpoint, **args), 2)
        other = create_model(bundle, replace(cfg, pb_mode="none"))
        self.addCleanup(other.close)
        with self.assertRaises(ValueError):
            other.load_state_dict(model.state_dict())
        with self.assertRaises(ValueError):
            restore_checkpoint(checkpoint, **dict(args, model=other))


if __name__ == "__main__":
    unittest.main()
