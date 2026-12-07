"""Readable progress, one metrics CSV and isolated native/Python diagnostics."""
from contextlib import contextmanager, redirect_stdout, redirect_stderr
import csv
from datetime import datetime
import os
from pathlib import Path
import sys
import traceback

from molgen.common.io import atomic_open
from molgen.scoring.specs import measured_values
from molgen.scoring.reporting import score_statistics


METRIC_FIELDS = (
    "round", "iteration", "batch", "session", "sample_count", "loss", "seconds",
    "raw_docking_count", "raw_docking_mean", "raw_qed_count", "raw_qed_mean",
    "scalar_reward_mean", "mean_log_reward", "failed_fraction",
    "floor_fraction", "mean_reaction_count", "policy_lr", "logZ_lr",
    "policy_grad_norm", "logZ_grad_norm",
)


def metric_fields(names):
    return METRIC_FIELDS + tuple(f"raw_{name}_{stat}" for name in names if name not in {"docking", "qed"}
                                 for stat in ("count", "mean"))


@contextmanager
def capture_diagnostics(path):
    """Capture C++ stderr as well as Python output; keep a clean console handle.

    File-descriptor redirection is process-local, never used in worker threads.
    StringIO/test console objects use only Python-level redirection.
    """
    original_stdout, original_stderr = sys.stdout, sys.stderr
    with Path(path).open("a", encoding="utf-8", buffering=1) as diagnostic:
        try:
            native = original_stdout.fileno() == 1 and original_stderr.fileno() == 2
        except (AttributeError, OSError, ValueError):
            native = False
        saved, console = [], original_stdout
        try:
            if native:
                original_stdout.flush()
                original_stderr.flush()
                for fd in (1, 2):
                    saved.append((fd, os.dup(fd)))
                console = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
                for fd, _ in saved:
                    os.dup2(diagnostic.fileno(), fd)
            with redirect_stdout(diagnostic), redirect_stderr(diagnostic):
                yield console
        finally:
            diagnostic.flush()
            for fd, duplicate in saved:
                os.dup2(duplicate, fd)
                os.close(duplicate)
            if native and console is not original_stdout:
                console.close()


def metric_row(metrics, batch_id, session_id, fields=METRIC_FIELDS):
    row = {key: metrics.get(key) for key in fields}
    row.update(round=metrics["iteration"]+1, batch=batch_id, session=session_id)
    rates = metrics.get("learning_rates") or {}
    row.update(policy_lr=rates.get("policy"), logZ_lr=rates.get("logZ"))
    return row


def stored_metric_rows(reader):
    """Reconstruct unified metrics even for logs written before raw-score logging."""
    for batch_id, session_id, metrics in reader.training_history():
        values = dict(metrics)
        values.update(reader.raw_score_summary(batch_id))
        values.update(reader.reward_summary(batch_id))
        yield metric_row(values, batch_id, session_id, metric_fields(reader.metric_names))


def summarize_scores(records, weights):
    """Small per-batch observation from existing CPU records; no database reread."""
    if not records or len(records) != len(weights):
        raise ValueError("Score/condition batch size mismatch")
    names = tuple(dict.fromkeys(["docking", "qed"] + [name for row in records for name in measured_values(row)]))
    scalars = []
    for row, condition in zip(records, weights):
        if len(row["reward"]) != len(condition):
            raise ValueError("Reward/condition dimensions differ")
        scalars.append(sum(value*weight for value, weight in zip(row["reward"], condition)))
    return dict(score_statistics(records, names), sample_count=len(records),
                scalar_reward_mean=sum(scalars)/len(scalars))


def value(number, digits=4):
    return "N/A" if number is None else f"{number:.{digits}f}"


class TrainingLog:
    def __init__(self, run_dir, total, metric_names=("docking", "qed")):
        self.root, self.total = Path(run_dir), total
        self.directory = self.root/"logs"
        self._text = self._csv = self._capture = None
        self._failure_logged = False
        self.metric_names = tuple(metric_names)
        self.fields = metric_fields(self.metric_names)

    def __enter__(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        self._text = (self.directory/"train.log").open("a", encoding="utf-8", buffering=1)
        self._capture = capture_diagnostics(self.directory/"runtime.log")
        try:
            self.console = self._capture.__enter__()
        except BaseException:
            self._text.close()
            raise
        return self

    def __exit__(self, kind, error, tb):
        try:
            if error is not None and not self._failure_logged:
                self.failure(error)
            if self._csv is not None:
                self._csv.close()
            self._text.close()
        finally:
            self._capture.__exit__(kind, error, tb)

    def message(self, text):
        line = f"[{datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S%z')}] [{self.root.name}] {text}\n"
        self._text.write(line)
        self.console.write(line)
        self.console.flush()

    def reset_metrics(self, history):
        """Rebuild from committed, non-superseded SQLite batches on resume."""
        if self._csv is not None:
            self._csv.close()
        path = self.directory/"metrics.csv"
        with atomic_open(path, encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=self.fields)
            writer.writeheader()
            for batch_id, session_id, metrics in history:
                writer.writerow(metric_row(metrics, batch_id, session_id, self.fields))
        self._csv = path.open("a", encoding="utf-8", newline="", buffering=1)
        self._writer = csv.DictWriter(self._csv, fieldnames=self.fields)

    def record(self, metrics, *, batch_id, session_id, console=True):
        row = metric_row(metrics, batch_id, session_id, self.fields)
        self._writer.writerow(row)
        self._csv.flush()
        labels = {"docking": "Dock", "qed": "QED"}
        raw = " | ".join(f"{labels.get(name, name)}={value(row[f'raw_{name}_mean'])}" for name in self.metric_names)
        text = (f"轮次 {row['round']}/{self.total} | Loss={value(row['loss'])} | {raw} | "
                f"奖励={value(row['scalar_reward_mean'], 6)} | "
                f"失败={value(100*row['failed_fraction'], 2)}% | 用时={value(row['seconds'], 2)}s")
        lines = f"[{datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S%z')}] [{self.root.name}] {text}\n"
        self._text.write(lines)
        if console:
            self.console.write(lines)
            self.console.flush()

    def failure(self, error):
        self._failure_logged = True
        traceback.print_exception(type(error), error, error.__traceback__, file=sys.stderr)
        brief = str(error).splitlines()[0] if str(error) else type(error).__name__
        self.message(f"{'已中断' if isinstance(error, KeyboardInterrupt) else '失败'}：{brief}；详情见 logs/runtime.log")
