from copy import deepcopy
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from rdkit import Chem
from molgen.models.conditioning import ConditionBatch
from molgen.scoring.raw import MolecularScorer, RawScoreBatch
from molgen.scoring.transforms import RewardConfig, RewardTransform
from molgen.config import DEFAULTS, validate_config, load_config
from molgen.training.schedules import SamplingSchedule
from molgen.storage.results import ResultStore
from molgen.experiments.planning import expand_study
from molgen.experiments.summary import summarize_run


class TrainingRedesignTests(unittest.TestCase):
    def test_unified_cli_pairs_targets_seeds_and_ablations(self):
        from molgen.training.cli import parser, resolve_request
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)/"study"
            args = parser().parse_args(["--config", str(root/"configs/train.json"), "--targets",
                str(root/"configs/targets/ADRB2.json"), str(root/"configs/targets/ALDH1.json"),
                "--repeats", "2", "--seed", "7", "--sweep", "reward.step_decay=[0.6,1.0]",
                "--set", "model.sampling_tau=0", "--output-root", str(output)])
            config, plan = resolve_request(args)
            self.assertIsNone(config)
            self.assertFalse(output.exists())
            self.assertEqual(len(plan["jobs"]), 8)
            self.assertEqual(len({j["id"] for j in plan["jobs"]}), 8)
            self.assertEqual({j["seed"] for j in plan["jobs"]}, {7, 8})
            self.assertTrue(all(j["config"]["model"]["sampling_tau"] == 0 for j in plan["jobs"]))
            for target in ("ADRB2", "ALDH1"):
                self.assertEqual(len([j for j in plan["jobs"] if j["target"] == target]), 4)

    def test_unified_cli_resets_target_geometry_and_infers_direct_backend(self):
        from molgen.training.cli import parser, resolve_request
        root = Path(__file__).resolve().parents[1]
        args = parser().parse_args(["--config", str(root/"configs/train.json"),
            "--receptor", "other.pdbqt", "--reference-ligand", "other.pdbqt",
            "--min-reactions", "2", "--max-reactions", "5", "--step-decay", "0.6"])
        config, plan = resolve_request(args)
        self.assertIsNone(plan)
        self.assertEqual(config["docking"]["backend"], "direct")
        self.assertEqual(config["docking"]["score_term"], "ENERGY")
        self.assertEqual(config["docking"]["reference_ligand"], str(Path("other.pdbqt").resolve()))
        self.assertIsNone(config["docking"]["center"])
        self.assertEqual(config["model"]["min_reaction_steps"], 2)
        self.assertEqual(config["model"]["max_reaction_steps"], 5)
        self.assertEqual(config["reward"]["step_decay"], .6)
        args.reference_ligand = None
        with self.assertRaises(ValueError):
            resolve_request(args)

    def test_unified_cli_rejects_ambiguous_or_ignored_options(self):
        from molgen.training.cli import parser, resolve_request
        for tokens in (["--step-decay", ".6", "--sweep", "reward.step_decay=[0.6,1.0]"],
                       ["--repeats", "2", "--device", "cuda:1"],
                       ["--study", "missing.json", "--iterations", "3"],
                       ["--set", "model.nonexistent=1"], ["--repeats", "0", "--output-root", "out"]):
            with self.subTest(tokens=tokens), self.assertRaises(ValueError):
                resolve_request(parser().parse_args(tokens))

    def test_original_valid_sbdd_formula_and_floor(self):
        raw = RawScoreBatch(("docking", "qed"), [
            dict(sample_index=i, status="scored", docking=-8., qed=.6, error=None) for i in range(4)], "batch")
        cond = ConditionBatch(torch.tensor([[.25, .75]]*4), torch.tensor([2., 4., 0., 64.]))
        result = RewardTransform(RewardConfig(mode="sbdd", step_decay=.5))(raw, torch.tensor([1, 2, 3, 100]), cond)
        expected = [max(-100., beta*math.log(max(1e-20, (.25*.8+.75*.6)*.5**k)))
                    for k, beta in zip([1, 2, 3, 100], [2, 4, 0, 64])]
        torch.testing.assert_close(result.log_targets, torch.tensor(expected))
        self.assertEqual(result.batch_id, "batch")

    def test_positive_docking_remains_raw_but_is_rejected_by_transform(self):
        backend = SimpleNamespace(predict_details=lambda smiles, batch_id=None:
                                  [SimpleNamespace(score=2., status="success", error=None)])
        scorer = MolecularScorer(docking=backend)
        raw = scorer([Chem.MolFromSmiles("CC")], batch_id="b")
        self.assertEqual(raw.records[0]["docking"], 2.)
        self.assertEqual(raw.records[0]["status"], "scored")
        result = RewardTransform(RewardConfig(mode="sbdd"))(
            raw, torch.tensor([0]), ConditionBatch(torch.tensor([[.5, .5]]), torch.tensor([32.])))
        self.assertEqual(result.log_targets.tolist(), [-100.])
        self.assertEqual(raw.records[0]["status"], "scored")
        self.assertEqual(result.records[0]["docking"], 2.)

    def test_beta_has_original_policy_encoding_and_raw_partition_input(self):
        cond = ConditionBatch(torch.ones(3, 1), torch.tensor([16., 40., 64.]), (16., 64.))
        torch.testing.assert_close(cond.policy_input[:, -1], torch.tensor([0., .5, 1.]))
        torch.testing.assert_close(cond.partition_input[:, -1], cond.beta)
        with self.assertRaises(ValueError):
            ConditionBatch(torch.ones(1, 1), torch.tensor([65.]), (16., 64.))

    def test_original_sampling_phase_boundaries(self):
        schedule = SamplingSchedule(DEFAULTS["sampling"], 1000)
        self.assertEqual(schedule.at(99).exploit_ratio, .5)
        self.assertAlmostEqual(schedule.at(100).cluster_temp_explore, 1.5)
        self.assertAlmostEqual(schedule.at(200).cluster_temp_explore, 1.25)
        self.assertEqual(schedule.at(300).exploit_ratio, 1.)
        self.assertEqual(schedule.at(300).cluster_temp_explore, 1.)
        cfg = dict(DEFAULTS["sampling"], exploration_phase=0., balanced_phase=0.)
        self.assertEqual(SamplingSchedule(cfg, 1).at(0).exploit_ratio, 1.)

    def test_unknown_and_conflicting_configuration_rejected(self):
        config = dict(deepcopy(DEFAULTS), data_root="/data", run_dir="/run")
        config["training"]["batch_size"] = True
        with self.assertRaises(ValueError):
            validate_config(config)
        config = dict(deepcopy(DEFAULTS), data_root="/data", run_dir="/run", typo=1)
        with self.assertRaises(ValueError):
            validate_config(config)
        config.pop("typo")
        config["reward"]["step_decay"] = 0.
        with self.assertRaises(ValueError):
            validate_config(config)

    def test_retired_chemistry_keys_are_rejected(self):
        for key, value in (("product_policy", "legacy_first"), ("reject_unchanged", False)):
            config = dict(deepcopy(DEFAULTS), data_root="/data", run_dir="/run")
            config["model"]["chemistry"][key] = value
            with self.assertRaisesRegex(ValueError, "Unknown configuration key"):
                validate_config(config)

    def test_cartesian_jobs_and_paired_seeds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/"train.json").write_text(json.dumps(dict(data_root="data", run_dir="unused")), encoding="utf-8")
            study = dict(name="synthetic", base_config="train.json", output_root="out", seeds=[1, 2],
                         grid={"reward.step_decay": [.5, 1.]},
                         variants=[dict(name="base", overrides={}), dict(name="no_ema", overrides={"model": {"sampling_tau": 0.}})])
            path = root/"study.json"
            path.write_text(json.dumps(study), encoding="utf-8")
            jobs = expand_study(path)["jobs"]
            self.assertEqual(len(jobs), 8)
            self.assertEqual(len({job["id"] for job in jobs}), 8)
            self.assertFalse((root/"out").exists())
            self.assertEqual(jobs[0]["config"]["data_root"], str((root/"data").resolve()))
            study["variants"][0]["overrides"] = {"reward": {"step_decay": .7}}
            path.write_text(json.dumps(study), encoding="utf-8")
            with self.assertRaises(ValueError):
                expand_study(path)

    def test_csv_interval_is_nonnegative_integer(self):
        config = dict(deepcopy(DEFAULTS), data_root="/data", run_dir="/run")
        for invalid in (-1, 1.5, True, "10"):
            config["training"]["csv_interval"] = invalid
            with self.assertRaises(ValueError):
                validate_config(config)
        config["training"]["csv_interval"] = 0
        self.assertEqual(validate_config(config)["training"]["csv_interval"], 0)

    def test_target_override_replaces_pipeline_paths_and_score_parser(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pipeline = dict(name="pipeline", docking=dict(receptor="protein.pdb", reference_ligand="ligand.mol2",
                                                         score_property="docking_score", backend="pipeline"))
            direct = dict(name="direct", docking=dict(receptor="receptor.pdbqt", center=[1., 2., 3.],
                                                     score_property="Uni-Dock RESULT", score_term="ENERGY", backend="direct"))
            for name, payload in (("pipeline.json", pipeline), ("direct.json", direct)):
                (root/name).write_text(json.dumps(payload), encoding="utf-8")
            base = root/"train.json"
            base.write_text(json.dumps(dict(data_root="data", run_dir="run", target="pipeline.json",
                                           reward=dict(mode="sbdd"), docking=dict(score_property="old_override"))), encoding="utf-8")
            config = load_config(base, target_path=root/"direct.json")
            self.assertIsNone(config["docking"]["reference_ligand"])
            self.assertEqual(config["docking"]["backend"], "direct")
            self.assertEqual(config["docking"]["score_property"], "Uni-Dock RESULT")
            self.assertEqual(config["docking"]["score_term"], "ENERGY")
            self.assertEqual(config["reward"]["mode"], "sbdd")

    def test_task_cli_rejects_backend_mismatch_and_preserves_two_objectives(self):
        import contextlib
        import io
        import train
        root = Path(__file__).resolve().parents[1]
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        target = Path(scratch.name)/"direct.json"
        target.write_text(json.dumps(dict(name="test", docking=dict(backend="direct", receptor="receptor.pdbqt",
            center=[1., 2., 3.], score_property="Uni-Dock RESULT", score_term="ENERGY"))), encoding="utf-8")
        args = ["train.py", "--config", str(root/"configs/train.json"), "--target",
                str(target), "--expect-backend", "direct",
                "--csv-interval", "7", "--iterations", "3", "--dry-run"]
        with patch("sys.argv", args), contextlib.redirect_stdout(io.StringIO()) as output:
            train.main()
        config = json.loads(output.getvalue())
        self.assertEqual(config["reward"]["mode"], "sbdd")
        self.assertEqual(config["training"]["csv_interval"], 7)
        self.assertEqual(config["training"]["iterations"], 3)
        args[args.index("--expect-backend")+1] = "pipeline"
        with patch("sys.argv", args), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                train.main()
        self.assertEqual(error.exception.code, 2)

    def test_raw_scores_survive_failed_transform_and_superseded_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)/"run"
            with ResultStore(run, metadata={"synthetic": True}) as store:
                receipt = store.record_sampled(0, [dict(smiles="CC", reaction_count=0)])
                record = dict(sample_index=0, status="scored", qed=.6, docking=None, error=None)
                store.record_raw_scores(receipt, [record])
                store.finish_batch(receipt, error="synthetic transform failure")
                payload = store.db.execute("SELECT raw_scores FROM samples").fetchone()[0]
                self.assertEqual(json.loads(payload)["qed"], .6)
                second = store.record_sampled(1, [dict(smiles="CC", reaction_count=0)])
                store.record_raw_scores(second, [record])
                store.record_scores(second, [dict(record, reward=[.6], log_target=math.log(.6))])
                store.finish_batch(second, metrics={"loss": 0.})
                self.assertEqual(summarize_run(run)["trained_samples"], 1)
                store.supersede_after(0)
                self.assertEqual(summarize_run(run)["trained_samples"], 0)
                self.assertEqual(store.db.execute("SELECT COUNT(*) FROM samples").fetchone()[0], 2)


if __name__ == "__main__":
    unittest.main()
