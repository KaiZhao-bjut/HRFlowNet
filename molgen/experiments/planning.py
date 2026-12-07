"""Freeze target x variant x grid x paired seed configurations."""
from copy import deepcopy
import hashlib
import itertools
import json
from pathlib import Path
import re
from molgen.config import load_config, load_target, read_json, resolve_paths, validate_config, merge
from molgen.scoring.specs import reward_specs


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError("Names must contain only letters, numbers, underscores or hyphens")
    return value


def override_path(config, path, value):
    parts = path.split(".")
    if parts[0] not in {"model", "reward", "conditions", "training", "sampling", "docking", "logging"}:
        raise ValueError(f"Unsupported sweep key: {path}")
    node = config
    for part in parts[:-1]:
        if not isinstance(node, dict) or part not in node:
            raise ValueError(f"Unknown sweep key: {path}")
        node = node[part]
    if not isinstance(node, dict) or parts[-1] not in node:
        raise ValueError(f"Unknown sweep key: {path}")
    if isinstance(node[parts[-1]], dict):
        if path != "docking" or value is not None:
            raise ValueError("Sweep individual fields instead of replacing sections (docking=null disables the backend)")
    node[parts[-1]] = deepcopy(value)


def leaves(value, prefix=""):
    for key, item in value.items():
        full = f"{prefix}.{key}" if prefix else key
        if isinstance(item, dict):
            yield from leaves(item, full)
        else:
            yield full


def expand_study(path, *, output_root=None):
    path = Path(path).resolve()
    spec = read_json(path)
    allowed = {"name", "base_config", "output_root", "targets", "seeds", "grid", "variants"}
    if set(spec)-allowed or not {"name", "base_config", "output_root", "seeds"} <= set(spec):
        raise ValueError("Study has missing or unknown keys")
    name(spec["name"])
    root = Path(output_root).expanduser().resolve() if output_root else (path.parent/spec["output_root"]).resolve()
    base = load_config(path.parent/spec["base_config"], validate=False)
    return plan_jobs(base, spec, directory=path.parent, output_root=root)


def plan_jobs(base, spec, *, directory, output_root, target_configs=None):
    """Expand a JSON study or CLI request with the same ordering and job identity."""
    directory, root = Path(directory), Path(output_root).expanduser().resolve()
    study_name = name(spec["name"])
    seeds = spec["seeds"]
    if not isinstance(seeds, list) or not seeds or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be a nonempty list of unique integers")
    target_paths = spec.get("targets", [None])
    if not isinstance(target_paths, list) or any(t is not None and not isinstance(t, str) for t in target_paths):
        raise ValueError("Targets must be a list of JSON paths")
    targets = []
    if target_configs is not None:
        if "targets" in spec:
            raise ValueError("Use target paths or in-memory target configurations, not both")
        if not isinstance(target_configs, list) or any(
                not isinstance(item, (list, tuple)) or len(item) != 2 for item in target_configs):
            raise ValueError("target_configs must be a list of (name, docking) pairs")
        targets = deepcopy(target_configs)
    else:
        for target in target_paths:
            targets.append(("target" if base["docking"] is not None else "_".join(v.name for v in reward_specs(base["reward"])[0]), base["docking"])
                           if target is None else load_target(directory/target))
    if not targets or len({name(t[0]) for t in targets}) != len(targets):
        raise ValueError("Targets must have unique names")
    variants = spec.get("variants", [{"name": "baseline", "overrides": {}}])
    if not variants or any(set(v) != {"name", "overrides"} for v in variants):
        raise ValueError("Variants require name and overrides")
    if len({name(v["name"]) for v in variants}) != len(variants):
        raise ValueError("Duplicate variant names")
    grid = spec.get("grid", {})
    if not isinstance(grid, dict) or any(not isinstance(v, list) or not v for v in grid.values()):
        raise ValueError("Grid values must be nonempty lists")
    jobs, seen = [], set()
    for (target_name, docking), variant, values, seed in itertools.product(
            targets, variants, itertools.product(*grid.values()), seeds):
        config = deepcopy(base)
        config["docking"] = deepcopy(docking)
        overrides = variant["overrides"]
        if set(overrides)-{"model", "reward", "conditions", "training", "sampling", "docking", "logging"}:
            raise ValueError("Variants may change scientific configuration only")
        if set(leaves(overrides)) & set(grid):
            raise ValueError("Variant and grid override the same parameter")
        config = merge(config, resolve_paths(overrides, directory))
        for key, value in zip(grid, values):
            if key in {"docking.receptor", "docking.reference_ligand", "docking.executable", "docking.engine_executable"}:
                raise ValueError("Put target paths in target files or named variants")
            override_path(config, key, value)
        config["seed"] = seed
        config["device"] = "cuda:0"
        # The scheduler assigns each run directory after computing its identity.
        config = validate_config(resolve_paths(config, directory), require_run=False)
        identity = {k: v for k, v in config.items() if k not in {"run_dir", "device"}}
        signature = digest(identity)
        if signature in seen:
            raise ValueError("Duplicate effective job configuration")
        seen.add(signature)
        job_id = f"{target_name}_{variant['name']}_s{seed}_{signature[:12]}"
        config["run_dir"] = str(root/"runs"/job_id)
        jobs.append(dict(id=job_id, target=target_name, variant=variant["name"], seed=seed,
                         configuration_hash=signature, config=config))
    return dict(name=study_name, output_root=str(root), jobs=jobs)
