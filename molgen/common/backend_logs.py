"""Bounded diagnostic logs; never remove inputs, poses or molecule records."""
from pathlib import Path
import re
import shutil
import warnings


class BackendLogs:
    def __init__(self, directory, *, mode="errors", keep_batches=20):
        if mode not in {"errors", "all"}:
            raise ValueError("docking log mode must be errors or all")
        if type(keep_batches) is not int or keep_batches < 1:
            raise ValueError("docking log retention must be a positive batch count")
        self.directory = Path(directory) if directory is not None else None
        self.mode, self.keep_batches = mode, keep_batches

    def save(self, source, batch_id, stage, *, failed):
        if self.directory is None or (not failed and self.mode != "all"):
            return
        if not re.fullmatch(r"[A-Za-z0-9_-]+", batch_id) or not re.fullmatch(r"[A-Za-z0-9_]+", stage):
            raise ValueError("Invalid diagnostic log identity")
        directory = self.directory/("errors" if failed else "success")
        try:
            if directory.is_symlink():
                raise OSError(f"Diagnostic subdirectory must not be a symlink: {directory}")
            directory.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, directory/f"batch-{batch_id}-{stage}.log")
            # Only this adapter's generated filenames are eligible for pruning.
            groups = {}
            for path in directory.iterdir():
                match = re.fullmatch(r"batch-([A-Za-z0-9_-]+)-(backend|ligandprep|direct)\.log", path.name)
                if match and path.is_file() and not path.is_symlink():
                    groups.setdefault(match[1], []).append(path)
            ordered = sorted(groups, key=lambda key: max(p.stat().st_mtime_ns for p in groups[key]), reverse=True)
            for batch in ordered[self.keep_batches:]:
                for path in groups[batch]:
                    path.unlink()
        except OSError as error:
            warnings.warn(f"Could not retain docking diagnostic log: {error}", RuntimeWarning)
