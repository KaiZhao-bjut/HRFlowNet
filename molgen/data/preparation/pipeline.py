"""Orchestrate a fresh build, validate, then atomically publish the data directory."""
from datetime import datetime, timezone
import importlib.metadata
import shutil
import time
import uuid
from molgen.data.bundle import FILES, SCHEMA_VERSION, STORAGE_FORMAT
from molgen.common.io import sha256_file, write_json
from molgen.data.preparation.stages import BuildContext, STAGES
from molgen.common.locking import FileLock


def _run(config):
    root = config.output.with_name(config.output.name + ".building-" + uuid.uuid4().hex[:12])
    root.mkdir(parents=True, exist_ok=False)
    for directory in ("molecules", "reactions", "clusters", "indices", "work"):
        (root / directory).mkdir()
    metadata = config.to_dict()
    write_json(root / "build_config.json", metadata)
    try:
        sources = {"blocks": sha256_file(config.input), "templates": sha256_file(config.templates)}
        context = BuildContext(config, root)
        stage_status = {}
        for index, (key, label, action) in enumerate(STAGES, 1):
            print(f"{index}/{len(STAGES)} {label}", flush=True)
            stage_status[key] = {"state": "running"}
            write_json(root / "stages.json", stage_status)
            started = time.monotonic()
            try:
                action(context)
            except BaseException as error:
                stage_status[key].update(state="failed", error=f"{type(error).__name__}: {error}",
                                         elapsed_seconds=time.monotonic()-started)
                write_json(root / "stages.json", stage_status)
                raise
            stage_status[key].update(state="completed", elapsed_seconds=time.monotonic()-started)
            write_json(root / "stages.json", stage_status)
        summary = context.summary
        if sources != {"blocks": sha256_file(config.input), "templates": sha256_file(config.templates)}:
            raise ValueError("构建期间源文件发生改变；本次数据不予发布")
        versions = {}
        for name in ("numpy", "rdkit", "faiss-cpu", "faiss-gpu"):
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                pass
        manifest = {"schema_version": SCHEMA_VERSION, "status": "complete", "summary": summary,
                    "storage_format": STORAGE_FORMAT,
                    "created_utc": datetime.now(timezone.utc).isoformat(), "config": metadata,
                    "source_sha256": sources, "versions": versions,
                    "files": {key: {"path": relative, "size": (root / relative).stat().st_size,
                                    "sha256": sha256_file(root / relative)} for key, relative in FILES.items()}}
        if not config.keep_work:
            shutil.rmtree(root / "work")
        # Fresh sibling destination only: completed datasets are never replaced.
        if config.output.exists():
            raise FileExistsError(config.output)
        write_json(root / "manifest.json", manifest)
        root.rename(config.output)
    except BaseException as error:
        if (root / "manifest.json").exists():
            (root / "manifest.json").unlink()
        write_json(root / "failure.json", {"type": type(error).__name__, "error": str(error)})
        print(f"构建未完成，诊断文件保留在: {root}")
        raise
    print(f"数据已准备完成: {config.output}")


def run(config):
    lock = config.output.with_name('.' + config.output.name + '.build.lock')
    with FileLock(lock):
        config.validate()
        _run(config)

