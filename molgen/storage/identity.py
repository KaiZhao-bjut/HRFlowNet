"""Portable, mandatory semantic identity for results and strict checkpoint resume."""
import hashlib
import importlib.metadata
import json
from pathlib import Path


def implementation_identity():
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    # Include every internal module, including nested preparation and configuration.
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    versions = {}
    for package in ("torch", "torch-geometric", "numpy", "rdkit"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "unavailable"
    return dict(source_sha256=digest.hexdigest(), dependencies=versions)


def make_run_configuration(model, scorer, sampling):
    if model.logZ_model.num_objectives != len(scorer.objective_names):
        raise ValueError("模型目标数与奖励模式不一致")
    if scorer.device != model.device:
        raise ValueError("奖励与模型设备不一致")
    config = dict(schema_version=1, dataset_id=model.env.dm.dataset_id,
                  model=model.semantic_config, scoring=scorer.configuration,
                  sampling=sampling.to_dict(), training=getattr(model, "training_configuration", None),
                  implementation=implementation_identity())
    return json.loads(json.dumps(config, allow_nan=False, sort_keys=True))


def fingerprint(configuration):
    return hashlib.sha256(json.dumps(configuration, allow_nan=False, sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()
