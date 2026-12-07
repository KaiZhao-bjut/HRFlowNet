"""Training subprocesses, GPU access and docking are mocked."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from scripts import train_pdbqt as workflow
from molgen.experiments import launcher


class PdbqtPlanningTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        base = self.root/"base.json"
        base.write_text(json.dumps(dict(data_root="data", run_dir="unused")), encoding="utf-8")
        self.config = workflow.settings()
        self.config.update(BASE_CONFIG=str(base), DATA_ROOT=str(self.root/"data"),
                           OUTPUT_ROOT=str(self.root/"output"), REPEATS=3, BASE_SEED=7)
        self.config["TARGETS"] = [dict(name=name, receptor=str(self.root/f"{name}.pdbqt"),
            ligand=str(self.root/f"{name}_ligand.pdbqt"), center=[1., 2., 3.], box_size=[26., 21., 20.])
            for name in ("A", "B")]
        self.config.update(GPU_IDS=[0, 1], PROCESSES_PER_GPU={0: 2, 1: 1})

    def test_target_experiment_seed_product_is_independent_and_does_not_write(self):
        plan = workflow.make_plan(self.config)
        self.assertEqual(len(plan["jobs"]), 12)
        self.assertEqual(len({job["id"] for job in plan["jobs"]}), 12)
        self.assertEqual({job["seed"] for job in plan["jobs"]}, {7, 8, 9})
        self.assertEqual({job["target"] for job in plan["jobs"]}, {"A", "B"})
        self.assertFalse((self.root/"output").exists())
        for job in plan["jobs"]:
            config = job["config"]
            self.assertEqual(config["device"], "cuda:0")
            self.assertEqual(config["docking"]["backend"], "direct")
            self.assertEqual(config["docking"]["score_term"], "ENERGY")
            self.assertEqual(config["model"]["chemistry"]["max_products"], 2)
            self.assertEqual(config["reward"]["step_decay"], .6)
            self.assertEqual(Path(config["run_dir"]).parts[-3:],
                             (job["target"], job["variant"], f"seed-{job['seed']}"))

    def test_docking_only_is_one_objective_qed_is_only_a_monitor(self):
        jobs = workflow.make_plan(self.config)["jobs"]
        config = next(job["config"] for job in jobs if job["variant"] == "docking_only")
        active, monitors = workflow.reward_specs(config["reward"])
        self.assertEqual([metric.name for metric in active], ["docking"])
        self.assertEqual([metric.name for metric in monitors], ["qed"])
        self.assertEqual(config["conditions"]["weights"], [1.])
        self.assertEqual(config["training"]["iterations"], 1000)
        self.assertEqual(config["training"]["batch_size"], 64)

    def test_python_settings_freeze_as_canonical_json_for_resume(self):
        self.config["CONDITIONS"] = {"policy_beta_bounds": (16., 64.)}
        plan = workflow.make_plan(self.config)
        self.assertEqual(plan, json.loads(json.dumps(plan)))
        self.assertEqual(plan["jobs"][0]["config"]["conditions"]["policy_beta_bounds"], [16., 64.])

    def test_pure_qed_runs_once_per_seed_without_redundant_targets(self):
        self.config["EXPERIMENTS"] = [dict(name="qed", objectives=["qed"], weights=[1.])]
        jobs = workflow.make_plan(self.config)["jobs"]
        self.assertEqual(len(jobs), 3)
        self.assertTrue(all(job["target"] == "untargeted" and job["config"]["docking"] is None for job in jobs))

    def test_qed_with_docking_monitor_still_expands_each_target(self):
        self.config["EXPERIMENTS"] = [dict(name="qed", objectives=["qed"], monitor_metrics=["docking"], weights=[1.])]
        jobs = workflow.make_plan(self.config)["jobs"]
        self.assertEqual(len(jobs), 6)
        self.assertTrue(all(job["config"]["docking"] is not None for job in jobs))

    def test_custom_similarity_reference_is_explicit_and_target_specific_without_docking(self):
        metric = dict(name="similarity", scorer="molgen.scoring.similarity:morgan_tanimoto",
                      parameters=dict(reference_smiles="CC"), transform=dict(min_value=0, max_value=1))
        self.config["EXPERIMENTS"] = [dict(name="qed_similarity", objectives=["qed", metric])]
        for target, smiles in zip(self.config["TARGETS"], ("CCO", "CCN")):
            target["metric_overrides"] = {"similarity": {"parameters": {"reference_smiles": smiles}}}
        jobs = workflow.make_plan(self.config)["jobs"]
        self.assertEqual(len(jobs), 6)
        for job in jobs:
            active, _ = workflow.reward_specs(job["config"]["reward"])
            expected = "CCO" if job["target"] == "A" else "CCN"
            self.assertEqual(active[1].parameters["reference_smiles"], expected)
            self.assertIsNone(job["config"]["docking"])

    def test_three_objectives_and_per_experiment_overrides_preserve_other_groups(self):
        metric = dict(name="similarity", scorer="molgen.scoring.similarity:morgan_tanimoto",
                      parameters=dict(reference_smiles="CCO"))
        self.config["EXPERIMENTS"][0].update(objectives=["docking", "qed", metric], weights=[.4, .3, .3],
            overrides=dict(reward=dict(step_decay=.8), training=dict(batch_size=32)))
        jobs = workflow.make_plan(self.config)["jobs"]
        first = next(job["config"] for job in jobs if job["variant"] == "docking_qed")
        second = next(job["config"] for job in jobs if job["variant"] == "docking_only")
        self.assertEqual(len(workflow.reward_specs(first["reward"])[0]), 3)
        self.assertEqual(first["conditions"]["weights"], [.4, .3, .3])
        self.assertEqual(first["reward"]["step_decay"], .8)
        self.assertEqual(first["training"]["batch_size"], 32)
        self.assertEqual(second["reward"]["step_decay"], .6)
        self.assertEqual(second["training"]["batch_size"], 64)

    def test_explicit_seeds_take_precedence_and_invalid_seeds_are_rejected(self):
        self.config.update(SEEDS=[3, 19], REPEATS=999)
        jobs = workflow.make_plan(self.config)["jobs"]
        self.assertEqual(len(jobs), 8)
        self.assertEqual({job["seed"] for job in jobs}, {3, 19})
        for seeds in ([], [True], [1, 1], [-1], [2**32]):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                workflow.make_plan(dict(self.config, SEEDS=seeds))

    def test_bad_formats_geometry_weights_and_repeated_effective_jobs_are_rejected(self):
        broken = deepcopy(self.config)
        broken["TARGETS"][0]["receptor"] = "protein.pdb"
        with self.assertRaises(ValueError):
            workflow.make_plan(broken)
        broken = deepcopy(self.config)
        broken["TARGETS"][0]["box_size"] = [0, 20, 20]
        with self.assertRaises(ValueError):
            workflow.make_plan(broken)
        broken = deepcopy(self.config)
        broken["EXPERIMENTS"][0]["weights"] = [1.]
        with self.assertRaises(ValueError):
            workflow.make_plan(broken)
        broken = deepcopy(self.config)
        other = deepcopy(broken["EXPERIMENTS"][0])
        other["name"] = "same_parameters"
        broken["EXPERIMENTS"].append(other)
        with self.assertRaisesRegex(ValueError, "相同训练配置"):
            workflow.make_plan(broken)

    def test_unknown_or_conflicting_overrides_are_not_silently_ignored(self):
        for alteration in (
                dict(overrides={"reward": {"objectives": ["qed"]}}),
                dict(overrides={"training": {"batchsize": 1}}),
                dict(overrides={"docking": {"center": [0, 0, 0]}})):
            broken = deepcopy(self.config)
            broken["EXPERIMENTS"][0].update(alteration)
            with self.subTest(alteration=alteration), self.assertRaises(ValueError):
                workflow.make_plan(broken)
        broken = deepcopy(self.config)
        broken["TARGETS"][0]["metric_overrides"] = {"typo": {"parameters": {}}}
        with self.assertRaises(ValueError):
            workflow.make_plan(broken)

    def test_gpu_list_and_counts_respect_inherited_physical_device_visibility(self):
        with patch.dict(launcher.os.environ, {"CUDA_VISIBLE_DEVICES": "0,1"}):
            self.assertEqual(workflow.resources(self.config), (["0", "1"], {"0": 2, "1": 1}))
        for gpus, counts in (([0, 0], {0: 1}), ([0], {0: 0}), ([True], {True: 1}), ([0], {1: 1})):
            with self.subTest(gpus=gpus, counts=counts), self.assertRaises(ValueError):
                workflow.resources(dict(self.config, GPU_IDS=gpus, PROCESSES_PER_GPU=counts))
        with patch.dict(launcher.os.environ, {"CUDA_VISIBLE_DEVICES": "1"}), self.assertRaises(ValueError):
            workflow.resources(self.config)

    def test_dry_run_does_not_import_scientific_modules_or_check_inputs_or_launch(self):
        with patch.object(workflow, "settings", return_value=self.config), \
             patch.dict(launcher.os.environ, {"CUDA_VISIBLE_DEVICES": "0,1"}), \
             patch.dict(workflow.sys.modules, {"torch": None, "rdkit": None, "numpy": None, "faiss": None}), \
             patch.object(workflow, "check_inputs") as check, patch.object(launcher, "launch") as launch, \
             redirect_stdout(io.StringIO()):
            self.assertEqual(workflow.main(["--dry-run"]), 0)
        check.assert_not_called()
        launch.assert_not_called()
        self.assertFalse((self.root/"output").exists())

    def test_run_passes_caps_and_resume_to_existing_launcher(self):
        with patch.object(workflow, "settings", return_value=self.config), \
             patch.dict(launcher.os.environ, {"CUDA_VISIBLE_DEVICES": "0,1"}), \
             patch.object(workflow, "check_inputs") as check, \
             patch.object(launcher, "launch", return_value=0) as launch, redirect_stdout(io.StringIO()):
            self.assertEqual(workflow.main(["--run", "--resume"]), 0)
        check.assert_called_once()
        self.assertEqual(launch.call_args.kwargs["processes_per_gpu"], {"0": 2, "1": 1})
        self.assertTrue(launch.call_args.kwargs["resume"])

    def test_preflight_deduplicates_data_checks_and_records_input_hashes(self):
        plan = workflow.make_plan(self.config)
        data = self.root/"data"
        data.mkdir()
        (data/"manifest.json").write_text("{}", encoding="utf-8")
        for target in self.config["TARGETS"]:
            for key in ("receptor", "ligand"):
                Path(target[key]).write_text("placeholder", encoding="utf-8")
        with patch("molgen.data.bundle.load_bundle") as load, patch.object(workflow.shutil, "which", return_value="/installed/tool"):
            workflow.check_inputs(plan)
        load.assert_called_once_with(str(data), verify_hashes=False)
        self.assertEqual(len(plan["input_sha256"]), 5)
        self.assertTrue(all(len(value) == 64 for value in plan["input_sha256"].values()))


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)/"study"
        self.root.mkdir()
        self.plan = dict(name="test", output_root=str(self.root), jobs=[
            dict(id=f"job{i}", target="A", variant="base", seed=i,
                 config=dict(run_dir=str(self.root/"runs"/f"job{i}"), device="cuda:0")) for i in range(6)])
        self.running, self.peak, self.finished, self.calls, self.attempts = {}, {}, set(), [], {}

    def process(self, command, *, env, **kwargs):
        job = Path(command[command.index("--config")+1]).stem
        gpu = env["CUDA_VISIBLE_DEVICES"]
        self.calls.append((job, gpu, command))
        self.attempts[job] = self.attempts.get(job, 0)+1
        self.running[gpu] = self.running.get(gpu, 0)+1
        self.peak[gpu] = max(self.peak.get(gpu, 0), self.running[gpu])
        owner = self
        failed = job == getattr(self, "fail_job", None) and self.attempts[job] <= getattr(self, "fail_times", 1)

        class Process:
            pid = 100000+len(owner.calls)
            polls = 0
            done = False

            def poll(self):
                self.polls += 1
                if self.polls == 1:
                    return None
                if not self.done:
                    self.done = True
                    owner.running[gpu] -= 1
                    if not failed:
                        owner.finished.add(job)
                return 7 if failed else 0
        return Process()

    def run_launcher(self, **kwargs):
        with patch.object(launcher, "FileLock"), \
             patch.object(launcher, "implementation_identity", return_value={"synthetic": True}), \
             patch.object(launcher.subprocess, "Popen", side_effect=self.process), \
             patch.object(launcher, "is_complete", side_effect=lambda job: job["id"] in self.finished), \
             patch.object(launcher.os, "killpg", create=True), patch.object(launcher.time, "sleep"), \
             patch("molgen.experiments.summary.summarize_study"), redirect_stdout(io.StringIO()):
            return launcher.launch(self.plan, gpus=kwargs.pop("gpus", ["0", "1"]), **kwargs)

    def test_asymmetric_caps_fill_devices_and_queue_without_oversubscription(self):
        self.assertEqual(self.run_launcher(processes_per_gpu={"0": 2, "1": 1}), 0)
        self.assertEqual(self.peak, {"0": 2, "1": 1})
        self.assertEqual(len(self.calls), 6)
        states = json.loads((self.root/"jobs.json").read_text(encoding="utf-8"))
        self.assertTrue(all(state["state"] == "completed" for state in states.values()))
        self.assertEqual(launcher.training_slots(["0", "1"], {"0": 2, "1": 1}), [("0", 1), ("1", 1), ("0", 2)])

    def test_default_remains_one_child_per_gpu(self):
        self.assertEqual(self.run_launcher(), 0)
        self.assertEqual(self.peak, {"0": 1, "1": 1})

    def test_one_failed_job_does_not_cancel_other_jobs(self):
        self.fail_job = "job0"
        self.assertEqual(self.run_launcher(processes_per_gpu=2), 1)
        states = json.loads((self.root/"jobs.json").read_text(encoding="utf-8"))
        self.assertEqual(states["job0"]["state"], "failed")
        self.assertEqual(sum(state["state"] == "completed" for state in states.values()), 5)

    def test_retry_is_bounded_and_clears_stale_error(self):
        self.fail_job = "job0"
        self.assertEqual(self.run_launcher(max_retries=1), 0)
        self.assertEqual(self.attempts["job0"], 2)
        states = json.loads((self.root/"jobs.json").read_text(encoding="utf-8"))
        self.assertEqual(states["job0"]["attempts"], 2)
        self.assertNotIn("error", states["job0"])

    def test_process_creation_failure_is_isolated_to_its_job(self):
        original = self.process
        def start(command, **kwargs):
            if "job0.json" in command[-1]:
                raise OSError("synthetic startup failure")
            return original(command, **kwargs)
        self.process = start
        self.assertEqual(self.run_launcher(), 1)
        self.assertEqual(len(self.finished), 5)
        state = json.loads((self.root/"jobs.json").read_text(encoding="utf-8"))["job0"]
        self.assertIn("synthetic startup failure", state["error"])

    def test_resume_can_change_resource_caps_and_skips_complete_jobs(self):
        self.assertEqual(self.run_launcher(processes_per_gpu=2), 0)
        before = len(self.calls)
        self.assertEqual(self.run_launcher(gpus=["1"], processes_per_gpu={"1": 1}, resume=True), 0)
        self.assertEqual(len(self.calls), before)
        self.plan["jobs"][0]["config"]["device"] = "cuda:1"
        with self.assertRaisesRegex(ValueError, "changed"):
            self.run_launcher(resume=True)

    def test_slot_counts_must_match_unique_gpus_and_be_positive_integers(self):
        for gpus, counts in ((["0", "0"], 1), (["0"], 0), (["0"], True), (["0"], {"1": 1}), (["0"], {"0": 1.5})):
            with self.subTest(gpus=gpus, counts=counts), self.assertRaises(ValueError):
                launcher.training_slots(gpus, counts)

    def test_failed_task_resumes_from_checkpoint_instead_of_starting_over(self):
        self.fail_job = "job0"
        self.assertEqual(self.run_launcher(), 1)
        run_dir = Path(self.plan["jobs"][0]["config"]["run_dir"])
        run_dir.mkdir(parents=True)
        (run_dir/"resolved.json").write_text("{}", encoding="utf-8")
        with patch.object(launcher, "checkpoint_reference", return_value=("checkpoint.pt", {"iteration": 3})) as checkpoint:
            self.assertEqual(self.run_launcher(resume=True), 0)
        checkpoint.assert_called_once_with(run_dir)
        self.assertEqual(self.calls[-1][0], "job0")
        self.assertIn("--resume", self.calls[-1][2])

    def test_existing_task_without_valid_checkpoint_does_not_silently_restart(self):
        self.fail_job = "job0"
        self.assertEqual(self.run_launcher(), 1)
        before = len(self.calls)
        run_dir = Path(self.plan["jobs"][0]["config"]["run_dir"])
        run_dir.mkdir(parents=True)
        (run_dir/"resolved.json").write_text("{}", encoding="utf-8")
        with patch.object(launcher, "checkpoint_reference", side_effect=ValueError("missing checkpoint")):
            self.assertEqual(self.run_launcher(resume=True), 1)
        self.assertEqual(len(self.calls), before)
        state = json.loads((self.root/"jobs.json").read_text(encoding="utf-8"))["job0"]
        self.assertIn("No valid checkpoint", state["error"])

    def test_interrupt_stops_active_children_and_keeps_pending_jobs(self):
        original = self.process
        def start(command, **kwargs):
            # The mocked cleanup below leaves these real log handles to the test.
            self.addCleanup(kwargs["stdout"].close)
            process = original(command, **kwargs)
            def interrupted():
                raise KeyboardInterrupt("synthetic interruption")
            process.poll = interrupted
            return process
        self.process = start
        with patch.object(launcher, "_stop_children") as stop, self.assertRaises(KeyboardInterrupt):
            self.run_launcher(processes_per_gpu={"0": 2, "1": 1})
        stop.assert_called_once()
        states = json.loads((self.root/"jobs.json").read_text(encoding="utf-8"))
        self.assertEqual(sum(state["state"] == "interrupted" for state in states.values()), 3)
        self.assertEqual(sum(state["state"] == "pending" for state in states.values()), 3)

    def test_cleanup_signals_descendants_even_after_training_parent_has_exited(self):
        process, log = Mock(pid=123456), Mock()
        process.poll.return_value = 0
        sigkill = getattr(launcher.signal, "SIGKILL", 9)
        with patch.object(launcher.os, "name", "posix"), \
                patch.object(launcher.signal, "SIGKILL", sigkill, create=True), \
                patch.object(launcher.os, "killpg", create=True) as kill:
            launcher._stop_children({("0", 1): (process, {}, log, 0.)})
        self.assertEqual(kill.call_args_list[0].args, (123456, launcher.signal.SIGTERM))
        self.assertEqual(kill.call_args_list[-1].args, (123456, sigkill))
        log.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
