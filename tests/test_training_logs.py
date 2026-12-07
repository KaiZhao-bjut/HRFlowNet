from contextlib import redirect_stdout, redirect_stderr
import csv
import io
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest

from molgen.common.backend_logs import BackendLogs
from molgen.training.logging import TrainingLog


def metrics(iteration=0):
    return dict(iteration=iteration, loss=453.2386, seconds=217.166, sample_count=64,
        raw_docking_count=20, raw_docking_mean=-6.5, raw_docking_best=-10.,
        raw_qed_count=28, raw_qed_mean=.6, raw_qed_best=.8,
        scalar_reward_mean=.09, mean_reward=.1, mean_log_reward=-81.33,
        failed_fraction=.578125, mean_reaction_count=2.4,
        learning_rates={"policy": .0001, "logZ": .001})


class TrainingLogTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_progress_and_csv_have_raw_scores_while_diagnostics_stay_separate(self):
        console, errors = io.StringIO(), io.StringIO()
        with redirect_stdout(console), redirect_stderr(errors):
            with TrainingLog(self.root, 1000) as log:
                log.reset_metrics([])
                print("synthetic native/Python diagnostic")
                print("synthetic warning", file=sys.stderr)
                log.record(metrics(), batch_id="batch1", session_id="session1")
        human = (self.root/"logs/train.log").read_text(encoding="utf-8")
        runtime = (self.root/"logs/runtime.log").read_text(encoding="utf-8")
        self.assertIn("轮次 1/1000", human)
        self.assertIn("Loss=453.2386", human)
        self.assertIn("Dock=-6.5000", human)
        self.assertIn("QED=0.6000", human)
        self.assertIn("奖励=0.090000", human)
        self.assertIn("217.17s", human)
        self.assertEqual(len(human.splitlines()), 1)
        self.assertNotIn("synthetic", human)
        self.assertNotIn("synthetic", console.getvalue())
        self.assertIn("synthetic warning", runtime)
        with (self.root/"logs/metrics.csv").open(encoding="utf-8", newline="") as stream:
            row = next(csv.DictReader(stream))
        self.assertEqual(row["round"], "1")
        self.assertEqual(row["batch"], "batch1")
        self.assertEqual(float(row["policy_lr"]), .0001)
        self.assertEqual(float(row["raw_docking_mean"]), -6.5)

    def test_resume_rebuild_removes_rolled_back_csv_rows(self):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            with TrainingLog(self.root, 3) as log:
                log.reset_metrics([])
                log.record(metrics(0), batch_id="kept", session_id="old")
                log.record(metrics(1), batch_id="rolled_back", session_id="old")
            with TrainingLog(self.root, 3) as log:
                log.reset_metrics([("kept", "old", metrics(0))])
                log.record(metrics(1), batch_id="retried", session_id="new", console=False)
        with (self.root/"logs/metrics.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row["batch"] for row in rows], ["kept", "retried"])
        self.assertEqual([row["round"] for row in rows], ["1", "2"])

    def test_failure_keeps_full_traceback_out_of_progress(self):
        console = io.StringIO()
        with redirect_stdout(console), redirect_stderr(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "synthetic failure"):
                with TrainingLog(self.root, 3):
                    raise ValueError("synthetic failure\nverbose backend output")
        self.assertIn("synthetic failure", console.getvalue())
        self.assertNotIn("verbose backend output", console.getvalue())
        runtime = (self.root/"logs/runtime.log").read_text(encoding="utf-8")
        self.assertIn("Traceback", runtime)
        self.assertIn("verbose backend output", runtime)

    def test_native_stderr_is_captured_and_console_descriptors_are_restored(self):
        code = """
import os, sys
from pathlib import Path
from molgen.training.logging import TrainingLog
with TrainingLog(Path(sys.argv[1]), 1) as log:
    log.message('CLEAN_PROGRESS')
    os.write(2, b'NATIVE_DIAGNOSTIC\\n')
    print('PYTHON_DIAGNOSTIC')
print('AFTER_CAPTURE')
"""
        result = subprocess.run([sys.executable, "-c", code, str(self.root)],
            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, check=True)
        self.assertIn("CLEAN_PROGRESS", result.stdout)
        self.assertIn("AFTER_CAPTURE", result.stdout)
        self.assertNotIn("DIAGNOSTIC", result.stdout+result.stderr)
        runtime = (self.root/"logs/runtime.log").read_text(encoding="utf-8")
        self.assertIn("NATIVE_DIAGNOSTIC", runtime)
        self.assertIn("PYTHON_DIAGNOSTIC", runtime)

    def test_success_logs_are_optional_and_failure_retention_is_by_batch(self):
        source = self.root/"source.log"
        source.write_text("backend output", encoding="utf-8")
        logs = BackendLogs(self.root/"docking", keep_batches=2)
        logs.save(source, "success", "direct", failed=False)
        self.assertFalse((self.root/"docking").exists())
        for number in range(3):
            for stage in ("ligandprep", "direct"):
                logs.save(source, f"id{number}", stage, failed=True)
                # Use different whole seconds on filesystems with coarse timestamps.
                path = self.root/"docking/errors"/f"batch-id{number}-{stage}.log"
                timestamp = number + 1
                os.utime(path, (timestamp, timestamp))
        remaining = {path.name for path in (self.root/"docking/errors").iterdir()}
        self.assertEqual(remaining, {f"batch-id{number}-{stage}.log" for number in (1, 2) for stage in ("ligandprep", "direct")})
        logs = BackendLogs(self.root/"all", mode="all", keep_batches=1)
        logs.save(source, "ok", "backend", failed=False)
        self.assertTrue((self.root/"all/success/batch-ok-backend.log").is_file())


if __name__ == "__main__":
    unittest.main()
