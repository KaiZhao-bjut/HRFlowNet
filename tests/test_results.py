import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from molgen.storage.results import ResultStore, ResultReader


class ResultJournalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name) / "run"
        self.metadata = {"dataset_id": "synthetic", "reward_mode": "qed"}

    def test_resume_preserves_unscored_and_failed_samples(self):
        with ResultStore(self.run, metadata=self.metadata) as writer:
            first = writer.record_sampled(0, [
                {"smiles": "CC", "reaction_count": 0},
                {"smiles": None, "reaction_count": 1, "terminal_reason": "reaction_failed", "error": "no_product"}])
            # Readable before scoring and before training finishes.
            with ResultReader(self.run) as reader:
                self.assertEqual(reader.db.execute("SELECT COUNT(*) FROM samples").fetchone()[0], 2)
        with ResultStore(self.run, metadata=self.metadata, resume=True) as writer:
            second = writer.record_sampled(0, [{"smiles": "CC", "reaction_count": 0}])
            self.assertNotEqual(first, second)
            writer.record_scores(second, [{"status": "scored", "qed": .7, "reward": [.7], "log_target": -.35667494}])
            writer.finish_batch(second, metrics={"loss": 1.0})
            export = writer.export("qed")
            with (export / "samples.csv").open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 3)
            self.assertTrue(any(r["generation_error"] == "no_product" for r in rows))
            with (export / "top_molecules.csv").open(encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(len(list(reader)), 1)
                self.assertNotIn("action_records", reader.fieldnames)
                self.assertTrue({"batch", "sample_index"} <= set(reader.fieldnames))

    def test_failed_config_check_does_not_poison_lock(self):
        with ResultStore(self.run, metadata=self.metadata):
            with self.assertRaises(RuntimeError):
                ResultStore(self.run, metadata=self.metadata, resume=True)
        with self.assertRaises(ValueError):
            ResultStore(self.run, metadata={"different": True}, resume=True)
        with ResultStore(self.run, metadata=self.metadata, resume=True):
            pass

    def test_failed_export_keeps_last_complete_snapshot(self):
        with ResultStore(self.run, metadata=self.metadata) as store:
            store.record_sampled(0, [dict(smiles="CC", reaction_count=0)])
            first = store.export("qed", completed_iteration=-1, reason="interrupted")
            previous = (store.results_dir/"latest_export.json").read_bytes()
            with patch("molgen.storage.results.write_json", side_effect=OSError("manifest write failed")):
                with self.assertRaises(OSError):
                    store.export("qed")
            self.assertEqual((store.results_dir/"latest_export.json").read_bytes(), previous)
            self.assertEqual(json.loads((first/"manifest.json").read_text())["reason"], "interrupted")
            # A failed snapshot must release its read transaction for later batches.
            store.record_sampled(1, [dict(smiles="CCC", reaction_count=0)])
            final = store.export("qed")
            with (final/"samples.csv").open(newline="", encoding="utf-8") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 2)

    def test_alignment_and_phase_guards(self):
        with ResultStore(self.run, metadata=self.metadata) as writer:
            batch = writer.record_sampled(0, [{"smiles": None, "reaction_count": 0}])
            with self.assertRaises(ValueError):
                writer.record_scores(batch, [{"status": "scored", "qed": .9, "reward": [.9], "log_target": -.10536052}])
            with self.assertRaises(ValueError):
                writer.finish_batch(batch)
            writer.record_scores(batch, [{"status": "invalid", "reward": [0.], "log_target": -100.}])
            with self.assertRaises(ValueError):
                writer.record_scores(batch, [{"status": "invalid", "reward": [0.], "log_target": -100.}])
            writer.finish_batch(batch, error="optimizer failed")
            with self.assertRaises(ValueError):
                writer.finish_batch(batch)

    def test_auto_csv_retention_preserves_manual_exports_and_all_samples(self):
        with ResultStore(self.run, metadata=self.metadata) as writer:
            writer.record_sampled(0, [dict(smiles="CC", reaction_count=0)])
            manual = writer.export("qed")
            old = writer.export("qed", reason="periodic", keep_last=1)
            writer.record_sampled(1, [dict(smiles="CCC", reaction_count=0)])
            latest = writer.export("qed", reason="interrupted", keep_last=1)
            self.assertFalse(old.exists())
            self.assertTrue(manual.is_dir())
            self.assertTrue(latest.is_dir())
            with (latest/"samples.csv").open(encoding="utf-8", newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 2)
            with patch("molgen.storage.results.write_json", side_effect=OSError("failed publication")):
                with self.assertRaises(OSError):
                    writer.export("qed", reason="periodic", keep_last=1)
            self.assertTrue(latest.is_dir())



    def test_routes_and_target_ranking_use_explicit_conditions(self):
        with ResultStore(self.run, metadata=self.metadata) as store:
            batch = store.record_sampled(0, [
                dict(smiles="CC", reaction_count=3, condition=[.3000000119, .6999999881], beta=32.),
                dict(smiles="CC", reaction_count=1, condition=[.3000000119, .6999999881], beta=32.),
                dict(smiles="CCC", reaction_count=1, condition=[.9, .1], beta=32.)])
            store.record_scores(batch, [
                dict(status="scored", qed=.8, docking=-8., reward=[.5, .5], log_target=-9.),
                dict(status="scored", qed=.8, docking=-8., reward=[.6, .6], log_target=-8.),
                dict(status="scored", qed=.8, docking=-8., reward=[.9, .9], log_target=-1.)])
            export = store.export("sbdd", ranking="target", weights=[.3, .7], beta=32.)
            with (export/"top_molecules.csv").open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["smiles"], "CC")
            self.assertEqual(rows[0]["reaction_count"], "1")
            with self.assertRaises(ValueError):
                store.export("sbdd", ranking="target")
            with (export/"best_routes.csv").open(encoding="utf-8", newline="") as stream:
                routes = list(csv.DictReader(stream))
            self.assertEqual(next(r for r in routes if r["smiles"] == "CC")["reaction_count"], "1")



if __name__ == "__main__":
    unittest.main()
