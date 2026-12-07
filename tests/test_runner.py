from copy import deepcopy
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from test_data_pipeline import build_tiny
from molgen.config import DEFAULTS
from molgen.training.runner import run_training
from molgen.storage.checkpoints import checkpoint_reference
from molgen.storage.checkpoints import save_checkpoint
from molgen.training.objective import check_and_clip_gradients
from molgen.storage.results import ResultStore
from molgen.training.session import SamplingSession


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        bundle = build_tiny(self.root)
        self.config = deepcopy(DEFAULTS)
        self.config.update(data_root=str(bundle), run_dir=str(self.root/"run"), device="cpu")
        self.config["model"].update(hidden_dim=16, output_dim=8, num_layers=1, num_heads=2,
                                    max_reaction_steps=1, min_reaction_steps=1, dropout=0., sampling_tau=.9)
        self.config["training"].update(iterations=3, batch_size=2, save_interval=1)
        self.config["conditions"].update(fixed_beta=32.)

    def test_resume_matches_uninterrupted_parameters_and_lr(self):
        run_training(self.config)
        path, _ = checkpoint_reference(self.config["run_dir"])
        expected = torch.load(path, map_location="cpu", weights_only=False)
        interrupted = deepcopy(self.config)
        interrupted["run_dir"] = str(self.root/"resumed")
        def save_then_interrupt(*args, **kwargs):
            result = save_checkpoint(*args, **kwargs)
            if kwargs["iteration"] == 0:
                raise KeyboardInterrupt("synthetic boundary interruption")
            return result
        with patch("molgen.storage.checkpoints.save_checkpoint", side_effect=save_then_interrupt):
            with self.assertRaises(KeyboardInterrupt):
                run_training(interrupted)
        # Output-only settings may change without invalidating scientific identity.
        interrupted["training"].update(csv_interval=1, save_interval=2, log_interval=2)
        interrupted["logging"].update(docking_mode="all", docking_keep_batches=5)
        run_training(interrupted, resume=True)
        path, pointer = checkpoint_reference(interrupted["run_dir"])
        actual = torch.load(path, map_location="cpu", weights_only=False)
        self.assertEqual(pointer["iteration"], 2)
        self.assertEqual(len(list(path.parent.glob("iteration-*.pt"))), 1)
        for network in ("policy", "logZ", "sampling_policy", "sampling_logZ"):
            for key, tensor in expected["model"][network].items():
                if isinstance(tensor, torch.Tensor):
                    torch.testing.assert_close(actual["model"][network][key], tensor)
                else:
                    self.assertEqual(actual["model"][network][key], tensor)
        self.assertEqual(actual["schedulers"], expected["schedulers"])
        log_root = Path(interrupted["run_dir"])/"logs"
        with (log_root/"metrics.csv").open(encoding="utf-8", newline="") as stream:
            metrics = list(csv.DictReader(stream))
        self.assertEqual([row["round"] for row in metrics], ["1", "2", "3"])
        self.assertEqual(len({row["batch"] for row in metrics}), 3)
        self.assertIn("恢复训练", (log_root/"train.log").read_text(encoding="utf-8"))
        self.assertIn("scalar_reward_mean", metrics[-1])
        for group in ("policy", "logZ"):
            self.assertEqual(actual["optimizers"][group]["param_groups"], expected["optimizers"][group]["param_groups"])

    def test_bad_logz_gradients_prevent_both_optimizer_steps(self):
        calls = []
        steps = []
        def unexpected_step(optimizer, *args, **kwargs):
            steps.append(1)
            raise AssertionError("Optimizer must not run before both gradient checks pass")
        def check(parameters, maximum):
            calls.append(1)
            if len(calls) == 2:
                raise FloatingPointError("synthetic bad logZ gradient")
            return check_and_clip_gradients(parameters, maximum)
        with patch("molgen.training.objective.check_and_clip_gradients", side_effect=check), \
                patch("torch.optim.Adam.step", new=unexpected_step):
            with self.assertRaises(FloatingPointError):
                run_training(self.config)
            self.assertEqual(steps, [])
        _, pointer = checkpoint_reference(self.config["run_dir"])
        self.assertEqual(pointer["iteration"], -1)

    def test_partial_optimizer_failure_keeps_initial_checkpoint(self):
        original_step = torch.optim.Adam.step
        steps = []
        def partial_step(optimizer, *args, **kwargs):
            steps.append(1)
            if len(steps) == 2:
                raise RuntimeError("synthetic second optimizer failure")
            return original_step(optimizer, *args, **kwargs)
        with patch("torch.optim.Adam.step", new=partial_step):
            with self.assertRaisesRegex(RuntimeError, "second optimizer"):
                run_training(self.config)
        _, pointer = checkpoint_reference(self.config["run_dir"])
        self.assertEqual(pointer["iteration"], -1)
        self.assertEqual(len(steps), 2)
        root = Path(self.config["run_dir"])
        pointer = json.loads((root/"results/latest_export.json").read_text())
        self.assertEqual(pointer["reason"], "failed")
        with (root/"results"/pointer["directory"]/"samples.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["phase"] == "failed" for row in rows))

    def test_periodic_csv_exists_before_interruption_and_final_covers_remainder(self):
        self.config["training"].update(csv_interval=2)
        original_sample = SamplingSession.sample
        observed = []
        def inspect_before_third_batch(session, iteration, *args, **kwargs):
            if iteration == 2:
                pointer = json.loads((session.store.results_dir/"latest_export.json").read_text())
                self.assertEqual(pointer["reason"], "periodic")
                self.assertEqual(pointer["completed_iteration"], 1)
                with (session.store.results_dir/pointer["directory"]/"samples.csv").open(newline="", encoding="utf-8") as stream:
                    self.assertEqual(len(list(csv.DictReader(stream))), 4)
                observed.append(pointer["directory"])
                raise KeyboardInterrupt("after periodic export")
            return original_sample(session, iteration, *args, **kwargs)
        with patch.object(SamplingSession, "sample", new=inspect_before_third_batch):
            with self.assertRaises(KeyboardInterrupt):
                run_training(self.config)
        root = Path(self.config["run_dir"])
        interrupted = json.loads((root/"results/latest_export.json").read_text())
        self.assertEqual(interrupted["reason"], "interrupted")
        self.assertFalse((root/"results"/observed[0]).exists())
        run_training(self.config, resume=True)
        final = json.loads((root/"results/latest_export.json").read_text())
        self.assertEqual(final["reason"], "completed")
        self.assertEqual(final["completed_iteration"], 2)
        with (root/"results"/final["directory"]/"samples.csv").open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            self.assertEqual(len(list(reader)), 6)
            self.assertNotIn("action_records", reader.fieldnames)
        snapshot = root/"results"/final["directory"]
        self.assertEqual(len(list(snapshot.glob("*.csv"))), 1)

    def test_csv_write_failure_does_not_stop_training_or_advance_export_pointer(self):
        self.config["training"].update(csv_interval=1)
        original_export = ResultStore.export
        attempts = []
        def export(store, *args, **kwargs):
            attempts.append(kwargs["reason"])
            if len(attempts) == 2:
                old = json.loads((store.results_dir/"latest_export.json").read_text())
                self.assertEqual(old["completed_iteration"], 0)
                raise OSError("synthetic CSV write failure")
            return original_export(store, *args, **kwargs)
        with patch.object(ResultStore, "export", new=export):
            run_training(self.config)
        self.assertEqual(attempts, ["periodic", "periodic", "completed"])
        root = Path(self.config["run_dir"])
        status = json.loads((root/"status.json").read_text())
        self.assertEqual(status["state"], "completed")
        self.assertIsNone(status["csv_export"]["error"])
        _, pointer = checkpoint_reference(root)
        self.assertEqual(pointer["iteration"], 2)

    def test_zero_interval_exports_only_at_completion(self):
        self.config["training"].update(csv_interval=0)
        original_export = ResultStore.export
        reasons = []
        def export(store, *args, **kwargs):
            reasons.append(kwargs["reason"])
            return original_export(store, *args, **kwargs)
        with patch.object(ResultStore, "export", new=export):
            run_training(self.config)
        self.assertEqual(reasons, ["completed"])

    def test_live_metrics_use_in_memory_scores_and_only_export_light_samples(self):
        with patch.object(ResultStore, "raw_score_summary", side_effect=AssertionError("live database reread")), \
             patch.object(ResultStore, "reward_summary", side_effect=AssertionError("live database reread")):
            run_training(self.config)
        root = Path(self.config["run_dir"])
        status = json.loads((root/"status.json").read_text(encoding="utf-8"))
        self.assertEqual(status["csv_export"]["detail"], "light")
        snapshot = Path(status["export_directory"])
        self.assertEqual({p.name for p in snapshot.iterdir()}, {"samples.csv", "manifest.json"})
        with (root/"logs/metrics.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 3)
        self.assertNotIn("raw_qed_best", rows[0])
        self.assertTrue(all(row["raw_qed_count"] for row in rows))


    def test_three_objective_training_resume_storage_and_logs_use_same_order(self):
        self.config["reward"].update(objectives=["qed", "mw", "tpsa"], monitor_metrics=["logp"])
        self.config["conditions"]["weights"] = [.5, .25, .25]
        run_training(self.config)
        root = Path(self.config["run_dir"])
        from molgen.storage.results import ResultReader
        with ResultReader(root) as reader:
            self.assertEqual(reader.objective_names, ("qed", "mw", "tpsa"))
            row = reader.db.execute("SELECT condition,reward FROM samples WHERE reward IS NOT NULL LIMIT 1").fetchone()
            self.assertEqual(len(json.loads(row[0])), 3)
            self.assertEqual(len(json.loads(row[1])), 3)
        with (root/"logs/metrics.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 3)
        self.assertTrue({"raw_mw_mean", "raw_tpsa_mean", "raw_logp_mean"} <= rows[0].keys())
        run_training(self.config, resume=True)
        altered = deepcopy(self.config)
        altered["reward"]["objectives"] = ["mw", "qed", "tpsa"]
        with self.assertRaises(ValueError):
            run_training(altered, resume=True)


if __name__ == "__main__":
    unittest.main()
