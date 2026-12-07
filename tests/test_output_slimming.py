from copy import deepcopy
import csv
import json
from pathlib import Path
import tempfile
import unittest

from molgen.common.routes import compact_actions, expand_actions, render_route
from molgen.experiments.summary import training_counts
from molgen.storage.results import ResultStore, ResultReader
from molgen.training.logging import summarize_scores


def actions():
    def row(kind, before, after, old, new, **extra):
        return dict(kind=kind, before_smiles=before, after_smiles=after,
                    reaction_count_before=old, reaction_count_after=new,
                    log_pf=-.25, log_behavior=-.3, error=None, **extra)
    return [row("select_cluster", None, None, 0, 0, cluster_id=3),
            row("initial_block", None, "CC", 0, 0, member={"mol_id": 4, "smiles": "CC"}),
            row("select_binary", "CC", "CC", 0, 0, template_id=7, order=1),
            row("select_cluster", "CC", "CC", 0, 0, cluster_id=8),
            row("binary", "CC", "CCC", 0, 1, template_id=7, member={"mol_id": 9, "smiles": "C"}),
            row("internal_jump", "CCC", "CCC", 1, 1),
            row("stop", "CCC", "CCC", 1, 1, terminal_reason="stop")]


class OutputSlimmingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.run = Path(temporary.name)/"run"
        self.store = ResultStore(self.run, metadata={"synthetic": True})
        self.addCleanup(self.store.close)

    def test_routes_roundtrip_without_losing_actions_probabilities_or_cleared_molecule(self):
        original = actions()
        untouched = deepcopy(original)
        compact = compact_actions(original)
        self.assertEqual(original, untouched)
        self.assertEqual(expand_actions(compact), original)
        self.assertLess(len(json.dumps(compact)), len(json.dumps(original)))
        self.assertEqual(render_route(expand_actions(compact)), "initial_block:CC -> binary:CCC")
        for reason, after in (("reaction_failed", None), ("reaction_failed", "CCC"), ("below_minimum", None)):
            failed = deepcopy(original)
            failed[-1].update(kind="unary", after_smiles=after, terminal_reason=reason, error="synthetic")
            self.assertEqual(expand_actions(compact_actions(failed)), failed)

    def test_automatic_snapshot_is_only_a_narrow_sample_table_without_rank_queries(self):
        self.store.record_sampled(0, [dict(smiles="CCC", reaction_count=1, action_records=actions())])
        statements = []
        self.store.db.set_trace_callback(statements.append)
        path = self.store.export("qed", reason="periodic", keep_last=1)
        self.store.db.set_trace_callback(None)
        self.assertEqual({p.name for p in path.iterdir()}, {"samples.csv", "manifest.json"})
        manifest = json.loads((path/"manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["detail"], "light")
        with (path/"samples.csv").open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
            self.assertFalse({"trajectory", "action_records", "raw_scores"} & set(reader.fieldnames))
        self.assertEqual(rows[0]["smiles"], "CCC")
        self.assertFalse(any("ROW_NUMBER" in sql.upper() or "ROUTE_TEXT(" in sql.upper() for sql in statements))

    def test_manual_full_export_restores_original_actions_and_text_from_compact_journal(self):
        original = actions()
        self.store.record_sampled(0, [dict(smiles="CCC", reaction_count=1,
            action_records=original, trajectory=render_route(original))])
        text, packed = self.store.db.execute("SELECT trajectory,action_records FROM samples").fetchone()
        self.assertEqual(text, "")
        self.assertEqual(expand_actions(json.loads(packed)), original)
        with ResultReader(self.run) as reader:
            export = reader.export("qed")
        self.assertEqual(len(list(export.glob("*.csv"))), 4)
        with (export/"samples.csv").open(newline="", encoding="utf-8") as stream:
            row = next(csv.DictReader(stream))
        self.assertEqual(json.loads(row["action_records"]), original)
        self.assertEqual(row["trajectory"], render_route(original))

    def test_historical_text_route_and_uncompressed_actions_remain_readable(self):
        original = actions()
        batch = self.store.record_sampled(0, [dict(smiles="CCC", reaction_count=1)])
        with self.store.db:
            self.store.db.execute("UPDATE samples SET trajectory=?,action_records=? WHERE batch=?",
                                  (render_route(original), json.dumps(original), batch))
        export = self.store.export("qed")
        with (export/"samples.csv").open(newline="", encoding="utf-8") as stream:
            row = next(csv.DictReader(stream))
        self.assertEqual(row["trajectory"], render_route(original))
        self.assertEqual(json.loads(row["action_records"]), original)

    def test_in_memory_metrics_match_recorded_values_without_zero_filling(self):
        records = [dict(docking=-8., qed=.6, reward=[.8, .6]),
                   dict(docking=4., qed=.8, reward=[0., 0.]),
                   dict(docking=None, qed=None, reward=[0., 0.])]
        values = summarize_scores(records, [[1., 0.], [.5, .5], [0., 1.]])
        self.assertEqual(values["raw_docking_count"], 2)
        self.assertEqual(values["raw_docking_mean"], -2.)
        self.assertEqual(values["raw_qed_count"], 2)
        self.assertAlmostEqual(values["raw_qed_mean"], .7)
        self.assertAlmostEqual(values["scalar_reward_mean"], .8/3)
        self.assertNotIn("raw_docking_best", values)

    def test_completion_counts_exclude_rolled_back_batches_without_analysis(self):
        for _ in range(2):
            batch = self.store.record_sampled(0, [dict(smiles="CC", reaction_count=0)])
            self.store.record_scores(batch, [dict(status="scored", qed=.5, reward=[.5], log_target=-1.)])
            self.store.finish_batch(batch, metrics={"iteration": 0, "loss": 1.})
            self.store.supersede_after(-1)
        batch = self.store.record_sampled(0, [dict(smiles="CC", reaction_count=0)])
        self.store.record_scores(batch, [dict(status="scored", qed=.5, reward=[.5], log_target=-1.)])
        self.store.finish_batch(batch, metrics={"iteration": 0, "loss": 1.})
        self.assertEqual(training_counts(self.run), dict(trained_samples=1, generated_samples=1, scored_samples=1))


if __name__ == "__main__":
    unittest.main()
