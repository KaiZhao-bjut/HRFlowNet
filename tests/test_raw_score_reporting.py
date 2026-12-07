from pathlib import Path
import tempfile
import unittest

from molgen.storage.results import ResultStore, ResultReader
from molgen.training.logging import stored_metric_rows


class RawScoreReportingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.run = self.root/"run"
        self.store = ResultStore(self.run, metadata={"synthetic": True})
        self.addCleanup(self.store.close)

    def scored_batch(self, iteration):
        receipt = self.store.record_sampled(iteration, [
            dict(smiles=smi, reaction_count=0, condition=[.5, .5]) for smi in ("CC", "CO", None, "CN")])
        records = [dict(sample_index=i, status=status, docking=dock, qed=qed, error=None)
                   for i, (status, dock, qed) in enumerate([
                       ("scored", -8., .6), ("docking_failed", 4., .8),
                       ("invalid", None, None), ("docking_failed", None, .4)])]
        self.store.record_raw_scores(receipt, records)
        self.store.record_scores(receipt, [dict(row, reward=[0., 0.], log_target=-100.) for row in records])
        self.store.finish_batch(receipt, metrics={"loss": 1.})
        return receipt

    def test_positive_scores_and_missing_values_have_explicit_denominators(self):
        receipt = self.scored_batch(0)
        values = self.store.raw_score_summary(receipt)
        self.assertEqual(values["sample_count"], 4)
        self.assertEqual(values["raw_docking_count"], 2)
        self.assertEqual(values["raw_docking_mean"], -2.)
        self.assertEqual(values["raw_docking_best"], -8.)
        self.assertEqual(values["raw_docking_negative_count"], 1)
        self.assertEqual(values["raw_docking_negative_mean"], -8.)
        self.assertEqual(values["raw_qed_count"], 3)
        self.assertAlmostEqual(values["raw_qed_mean"], .6)
        self.assertEqual(values["raw_qed_best"], .8)

    def test_unmeasured_batch_reports_null_means_instead_of_penalty_or_zero(self):
        receipt = self.store.record_sampled(0, [dict(smiles=None, reaction_count=0)])
        values = self.store.raw_score_summary(receipt)
        self.assertEqual(values["raw_docking_count"], 0)
        self.assertEqual(values["raw_qed_count"], 0)
        self.assertIsNone(values["raw_docking_mean"])
        self.assertIsNone(values["raw_qed_mean"])

    def test_weighted_reward_summary_uses_each_samples_condition_and_includes_failures(self):
        receipt = self.store.record_sampled(0, [
            dict(smiles="CC", reaction_count=1, condition=[1., 0.]),
            dict(smiles="CO", reaction_count=1, condition=[0., 1.]),
            dict(smiles=None, reaction_count=0, condition=[.5, .5])])
        rows = [
            dict(status="scored", docking=-4., qed=.8, reward=[.4, .8], log_target=-10.),
            dict(status="scored", docking=-9., qed=.3, reward=[.9, .3], log_target=-12.),
            dict(status="invalid", docking=None, qed=None, reward=[0., 0.], log_target=-100.)]
        self.store.record_scores(receipt, rows)
        self.assertAlmostEqual(self.store.reward_summary(receipt)["scalar_reward_mean"], (.4+.3)/3)

    def test_training_history_omits_superseded_batch_and_keeps_iteration(self):
        old = self.scored_batch(0)
        self.store.supersede_after(-1)
        new = self.scored_batch(0)
        history = list(self.store.training_history())
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0][0], new)
        self.assertNotEqual(history[0][0], old)
        self.assertEqual(history[0][2]["iteration"], 0)

    def test_retried_iterations_keep_batch_identity_and_exclude_superseded(self):
        old = self.scored_batch(0)
        self.store.supersede_after(-1)
        new = self.scored_batch(0)
        with ResultReader(self.run) as reader:
            rows = list(reader.iteration_scores())
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["batch"], new)
            self.assertEqual(rows[0]["round"], 1)
            history = list(reader.iteration_scores(include_untrained=True))
            self.assertEqual({row["batch"] for row in history}, {old, new})
            self.assertEqual({row["phase"] for row in history}, {"trained", "superseded"})

    def test_retained_unary_and_discarded_binary_failures_both_persist(self):
        receipt = self.store.record_sampled(0, [
            dict(smiles="CC", reaction_count=1, terminal_reason="reaction_failed", error="unary no_product"),
            dict(smiles=None, reaction_count=1, terminal_reason="reaction_failed", error="binary no_product")])
        rows = self.store.db.execute("SELECT smiles,status,terminal_reason FROM samples WHERE batch=? ORDER BY sample_index",
                                     (receipt,)).fetchall()
        self.assertEqual(rows, [("CC", "sampled", "reaction_failed"), (None, "invalid", "reaction_failed")])
        with self.assertRaises(ValueError):
            self.store.record_sampled(1, [dict(smiles="CC", reaction_count=0, terminal_reason="unknown")])

    def test_reading_raw_scores_preserves_batch_state(self):
        self.scored_batch(27)
        with ResultReader(self.run) as reader:
            rows = list(reader.iteration_scores())
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["iteration"], 27)
        self.assertEqual(rows[0]["round"], 28)
        self.assertEqual(rows[0]["raw_docking_mean"], -2.)
        self.assertEqual(self.store.db.execute("SELECT phase FROM batches").fetchone()[0], "trained")

    def test_reconstructs_unified_metrics_for_pre_logging_database(self):
        self.scored_batch(27)
        with ResultReader(self.run) as reader:
            rows = list(stored_metric_rows(reader))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["loss"], 1.)
        self.assertEqual(rows[0]["raw_docking_mean"], -2.)
        self.assertEqual(rows[0]["scalar_reward_mean"], 0.)
        self.assertEqual(rows[0]["round"], 28)


if __name__ == "__main__":
    unittest.main()
