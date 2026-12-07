from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
import csv
import io
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from rdkit import Chem

from molgen.config import DEFAULTS, load_config, validate_config
from molgen.models.conditioning import ConditionBatch
from molgen.scoring.raw import MolecularScorer
from molgen.scoring.service import MolecularReward
from molgen.scoring.specs import TransformSpec, resolve_specs
from molgen.scoring.transforms import RewardConfig, RewardTransform
from molgen.storage.identity import fingerprint
from molgen.storage.results import ResultStore, ResultReader
from molgen.training.logging import TrainingLog, summarize_scores, stored_metric_rows


def engine(score=-8.0, status="success"):
    return SimpleNamespace(configuration={"synthetic": True},
        predict_details=lambda smiles, batch_id=None: [
            SimpleNamespace(score=score, status=status, error=None) for _ in smiles])


def conditions(size, width):
    return ConditionBatch(torch.full((size, width), 1.0/width), torch.full((size,), 32.0))


def atom_score(molecule, *, factor=1.0):
    return molecule.GetNumAtoms()*factor


def file_score(molecule, *, weights_file):
    return float(Path(weights_file).read_text(encoding="utf-8"))


class ObjectiveTests(unittest.TestCase):
    def test_explicit_default_objectives_match_preset_values_failures_and_targets_exactly(self):
        mols = [Chem.MolFromSmiles("CCO"), Chem.MolFromSmiles("c1ccccc1"), None]
        counts = torch.tensor([1, 3, 0])
        cond = ConditionBatch(torch.tensor([[.25, .75], [1., 0.], [.5, .5]]), torch.tensor([16., 64., 32.]))
        preset = MolecularReward(RewardConfig(mode="sbdd", step_decay=.6), docking=engine())
        explicit = MolecularReward(RewardConfig(objectives=["docking", "qed"], step_decay=.6), docking=engine())
        left, right = preset(mols, counts, cond), explicit(mols, counts, cond)
        torch.testing.assert_close(left.values, right.values, rtol=0, atol=0)
        torch.testing.assert_close(left.log_targets, right.log_targets, rtol=0, atol=0)
        self.assertEqual(left.failed_mask.tolist(), right.failed_mask.tolist())
        # Independent original formula, not just two paths through the same code.
        q = left.records[0]["qed"]
        expected = torch.tensor([.8*.6, q*.6], dtype=torch.float32)
        torch.testing.assert_close(left.values[0], expected, rtol=0, atol=0)
        target = 16*torch.log((expected*cond.weights[0]).sum().clamp(min=1e-20))
        torch.testing.assert_close(left.log_targets[0], target.clamp(min=-100), rtol=0, atol=0)

    def test_true_docking_only_never_calls_qed_and_has_one_condition_dimension(self):
        scorer = MolecularReward(RewardConfig(objectives=["docking"]), docking=engine())
        with patch("molgen.scoring.metrics.QED.qed", side_effect=AssertionError("QED must not run")):
            result = scorer([Chem.MolFromSmiles("CC")], torch.tensor([0]), conditions(1, 1))
        self.assertEqual(scorer.objective_names, ("docking",))
        self.assertEqual(result.values.shape, (1, 1))
        self.assertFalse(result.failed_mask.item())
        self.assertIsNone(result.records[0]["qed"])

    def test_failed_monitor_does_not_fail_objective_or_block_docking(self):
        scorer = MolecularReward(RewardConfig(objectives=["docking"], monitor_metrics=["qed"]), docking=engine())
        with patch("molgen.scoring.metrics.QED.qed", side_effect=ValueError("synthetic monitor failure")):
            result = scorer([Chem.MolFromSmiles("CC")], torch.tensor([1]), conditions(1, 1))
        row = result.records[0]
        self.assertEqual(row["status"], "scored")
        self.assertEqual(row["metric_status"]["qed"], "failed")
        self.assertEqual(row["docking"], -8.)
        self.assertFalse(result.failed_mask.item())
        self.assertNotEqual(result.log_targets.item(), -100.)

    def test_zero_weight_objective_is_still_required_unless_explicitly_removed(self):
        scorer = MolecularReward(RewardConfig(mode="sbdd"), docking=engine())
        cond = ConditionBatch(torch.tensor([[1., 0.]]), torch.tensor([32.]))
        with patch("molgen.scoring.metrics.QED.qed", side_effect=ValueError("required failure")):
            result = scorer([Chem.MolFromSmiles("CC")], torch.tensor([0]), cond)
        self.assertTrue(result.failed_mask.item())
        self.assertEqual(result.log_targets.item(), -100.)

    def test_monitor_docking_failure_keeps_qed_training_eligible(self):
        scorer = MolecularReward(RewardConfig(objectives=["qed"], monitor_metrics=["docking"]),
                                  docking=engine(None, "failed"))
        result = scorer([Chem.MolFromSmiles("CC")], torch.tensor([0]), conditions(1, 1))
        self.assertFalse(result.failed_mask.item())
        self.assertEqual(result.records[0]["metric_status"]["docking"], "failed")

    def test_three_objectives_and_monitor_have_separate_dimensions(self):
        scorer = MolecularReward(RewardConfig(objectives=["docking", "qed",
            {"name": "logp", "transform": {"kind": "gaussian", "center": 2, "width": 1}}],
            monitor_metrics=["mw"]), docking=engine())
        result = scorer([Chem.MolFromSmiles("CCO")], torch.tensor([2]), conditions(1, 3))
        self.assertEqual(result.values.shape, (1, 3))
        self.assertEqual(result.condition_input.shape, (1, 4))
        self.assertEqual(set(result.records[0]["metrics"]), {"docking", "qed", "logp", "mw"})
        self.assertFalse(result.failed_mask.item())

    def test_order_mismatch_is_rejected(self):
        raw = MolecularScorer(docking=engine())([Chem.MolFromSmiles("CC")])
        with self.assertRaises(ValueError):
            RewardTransform(RewardConfig(objectives=["qed", "docking"]))(
                raw, torch.tensor([0]), conditions(1, 2))

    def test_transform_domains_and_stable_negative_positive_utilities(self):
        self.assertEqual(TransformSpec(kind="sigmoid").apply(-1e30), 0.)
        self.assertEqual(TransformSpec(kind="sigmoid").apply(1e30), 1.)
        self.assertEqual(TransformSpec(kind="gaussian", center=2).apply(2), 1.)
        self.assertAlmostEqual(TransformSpec(kind="sigmoid", direction="minimize").apply(2), 1/(1+math.exp(2)))
        self.assertEqual(TransformSpec(direction="minimize", offset=10).apply(8), 2)
        for transform, value in ((TransformSpec(), -1), (TransformSpec(), float("nan")),
                                 (TransformSpec(max_value=0, max_inclusive=False), 0)):
            with self.assertRaises(ValueError):
                transform.apply(value)

    def test_configuration_rejects_empty_duplicate_misspelled_and_ambiguous_metrics(self):
        for spec in ({"objectives": []}, {"objectives": ["qed", "qed"]},
                     {"objectives": ["qed"], "monitor_metrics": ["qed"]},
                     {"objectives": ["unknown"]},
                     {"objectives": [{"name": "qed", "scorer": "mw"}]},
                     {"objectives": [{"name": "mw", "parameters": {"bogus": 1}}]},
                     {"objectives": [{"name": "mw", "transform": {"typo": 1}}]}):
            with self.subTest(spec=spec), self.assertRaises((ValueError, TypeError)):
                resolve_specs(**spec)

    def test_weights_and_docking_requirement_follow_selected_metrics(self):
        config = deepcopy(DEFAULTS)
        config.update(data_root="data", run_dir="run")
        config["reward"].update(objectives=["qed", "mw", "tpsa"])
        config["conditions"]["weights"] = [.2, .3, .5]
        validate_config(config)
        config["conditions"]["weights"] = [1.]
        with self.assertRaises(ValueError):
            validate_config(config)
        config["reward"].update(objectives=["qed"], monitor_metrics=["docking"])
        with self.assertRaises(ValueError):
            validate_config(config)

    def test_external_function_parameters_and_file_hash_are_bound_to_identity(self):
        scorer = MolecularScorer(objectives=[dict(name="atoms", scorer="test_objectives:atom_score", parameters={"factor": .2})])
        raw = scorer([Chem.MolFromSmiles("CCC")])
        self.assertAlmostEqual(raw.records[0]["metrics"]["atoms"], .6)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/"weights.txt"
            path.write_text("0.4", encoding="utf-8")
            spec = dict(name="activity", scorer="test_objectives:file_score", files={"weights_file": str(path)})
            before = MolecularScorer(objectives=[spec]).configuration
            path.write_text("0.8", encoding="utf-8")
            after = MolecularScorer(objectives=[spec]).configuration
            self.assertNotEqual(fingerprint(before), fingerprint(after))

    def test_configuration_is_json_canonical_for_session_and_checkpoint_comparisons(self):
        scorer = MolecularReward(RewardConfig(objectives=["qed", "mw"], monitor_metrics=["logp"]))
        self.assertEqual(scorer.configuration, json.loads(json.dumps(scorer.configuration)))

    def test_monitor_backend_exception_is_recorded_while_required_backend_exception_remains_fatal(self):
        backend = engine()
        backend.predict_details = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("backend unavailable"))
        mols = [Chem.MolFromSmiles("CC")]
        observer = MolecularReward(RewardConfig(objectives=["qed"], monitor_metrics=["docking"]), docking=backend)
        result = observer(mols, torch.tensor([0]), conditions(1, 1))
        self.assertFalse(result.failed_mask.item())
        self.assertIn("backend unavailable", result.records[0]["metric_errors"]["docking"])
        required = MolecularReward(RewardConfig(objectives=["docking"]), docking=backend)
        with self.assertRaisesRegex(RuntimeError, "backend unavailable"):
            required(mols, torch.tensor([0]), conditions(1, 1))

    def test_custom_method_source_change_invalidates_identity(self):
        import importlib
        with tempfile.TemporaryDirectory() as temporary:
            module_path = Path(temporary)/"objective_test_plugin.py"
            module_path.write_text("def score(mol):\n    return 0.5\n", encoding="utf-8")
            with patch.object(sys, "path", [temporary, *sys.path]), patch.dict(sys.modules):
                importlib.invalidate_caches()
                spec = {"name": "activity", "scorer": "objective_test_plugin:score"}
                before = MolecularScorer(objectives=[spec]).configuration
                module_path.write_text("def score(mol):\n    return 0.8\n", encoding="utf-8")
                after = MolecularScorer(objectives=[spec]).configuration
                self.assertNotEqual(fingerprint(before), fingerprint(after))

    def test_custom_file_paths_resolve_relative_to_training_json(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/"train.json"
            path.write_text(json.dumps(dict(data_root="data", run_dir="run", reward=dict(objectives=[
                dict(name="activity", scorer="test_objectives:file_score", files={"weights_file": "weights.txt"})]))), encoding="utf-8")
            config = load_config(path)
            self.assertEqual(config["reward"]["objectives"][0]["files"]["weights_file"], str((path.parent/"weights.txt").resolve()))

    def test_cli_can_switch_default_target_configuration_to_non_docking_objectives(self):
        from molgen.training.cli import parser, resolve_request
        root = Path(__file__).resolve().parents[1]
        config, plan = resolve_request(parser().parse_args(["--config", str(root/"configs/train.json"),
            "--objectives", "qed", "--monitor-metrics", "mw"]))
        self.assertIsNone(plan)
        self.assertIsNone(config["docking"])
        self.assertEqual(config["reward"]["objectives"], ["qed"])
        with self.assertRaises(ValueError):
            resolve_request(parser().parse_args(["--study", "unused.json", "--monitor-metrics"]))


class ObjectiveStorageTests(unittest.TestCase):
    def test_arbitrary_objectives_survive_raw_commit_light_full_export_and_resume(self):
        config = RewardConfig(objectives=["mw"], monitor_metrics=["qed"])
        metadata = {"scoring": {"reward": config.to_dict()}}
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)/"run"
            with ResultStore(run, metadata=metadata) as store:
                batch = store.record_sampled(0, [dict(smiles="CC", reaction_count=0, condition=[1.], beta=32.)])
                raw = dict(sample_index=0, status="scored", metrics={"mw": 30., "qed": None},
                           docking=None, qed=None, metric_status={"mw": "success", "qed": "failed"})
                store.record_raw_scores(batch, [raw])
                store.record_scores(batch, [dict(raw, reward=[30.], log_target=32*math.log(30.))])
                values = summarize_scores([dict(raw, reward=[30.])], [[1.]])
                store.finish_batch(batch, metrics=dict(values, loss=1., iteration=0, seconds=.1, failed_fraction=0.))
                self.assertEqual(store.raw_score_summary(batch)["raw_mw_mean"], 30.)
                light = store.export(reason="periodic")
                with (light/"samples.csv").open(encoding="utf-8", newline="") as stream:
                    row = next(csv.DictReader(stream))
                self.assertEqual(float(row["raw_mw"]), 30.)
                full = store.export(ranking="target", weights=[1.], beta=32.)
                with (full/"top_molecules.csv").open(encoding="utf-8", newline="") as stream:
                    self.assertEqual(len(list(csv.DictReader(stream))), 1)
            with ResultStore(run, metadata=metadata, resume=True) as store:
                self.assertEqual(store.objective_names, ("mw",))
                self.assertEqual(list(stored_metric_rows(store))[0]["raw_mw_mean"], 30.)
            altered = {"scoring": {"reward": RewardConfig(objectives=["qed"]).to_dict()}}
            with self.assertRaises(ValueError):
                ResultStore(run, metadata=altered, resume=True)

    def test_gaussian_default_report_ranks_closest_to_center(self):
        config = RewardConfig(objectives=[{"name": "logp", "transform": {"kind": "gaussian", "center": 2, "width": 1}}])
        with tempfile.TemporaryDirectory() as temporary:
            with ResultStore(Path(temporary)/"run", metadata={"scoring": {"reward": config.to_dict()}}) as store:
                batch = store.record_sampled(0, [dict(smiles=s, reaction_count=0) for s in ("CC", "CCC")])
                store.record_scores(batch, [dict(status="scored", metrics={"logp": x}, reward=[1.], log_target=0.) for x in (2., 5.)])
                path = store.export()
                with (path/"top_molecules.csv").open(encoding="utf-8", newline="") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual([row["smiles"] for row in rows], ["CC", "CCC"])

    def test_custom_docking_domain_does_not_inherit_legacy_negative_energy_or_qed_filter(self):
        config = RewardConfig(objectives=[{"name": "docking", "transform": {"kind": "sigmoid", "max_value": None}}, "qed"])
        with tempfile.TemporaryDirectory() as temporary:
            with ResultStore(Path(temporary)/"run", metadata={"scoring": {"reward": config.to_dict()}}) as store:
                batch = store.record_sampled(0, [dict(smiles="CC", reaction_count=0)])
                store.record_scores(batch, [dict(status="scored", metrics={"docking": 2., "qed": .4}, reward=[.01, .4], log_target=-10.)])
                path = store.export()
                with (path/"top_molecules.csv").open(encoding="utf-8", newline="") as stream:
                    self.assertEqual(len(list(csv.DictReader(stream))), 1)

    def test_logging_includes_extra_metrics_without_increasing_file_count(self):
        values = summarize_scores([dict(metrics={"mw": 30.}, reward=[30.])], [[1.]])
        values.update(iteration=0, loss=1., seconds=.1, failed_fraction=0.)
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            with TrainingLog(temporary, 1, metric_names=("mw",)) as log:
                log.reset_metrics([])
                log.record(values, batch_id="batch", session_id="session")
            directory = Path(temporary)/"logs"
            with (directory/"metrics.csv").open(encoding="utf-8", newline="") as stream:
                self.assertEqual(float(next(csv.DictReader(stream))["raw_mw_mean"]), 30.)
            self.assertIn("mw=30.0000", (directory/"train.log").read_text(encoding="utf-8"))
            self.assertEqual({p.name for p in directory.iterdir()}, {"train.log", "metrics.csv", "runtime.log"})


if __name__ == "__main__":
    unittest.main()
