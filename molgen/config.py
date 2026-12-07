"""Strict JSON configuration; standard library only, safe for planning dry runs."""
from copy import deepcopy
import json
import math
from pathlib import Path
from molgen.scoring.specs import reward_specs

DEFAULTS = {
    "data_root": None, "run_dir": None, "device": "cuda:0", "seed": 1,
    "model": {"pb_mode": "none", "pb_workers": 1, "pb_cache_size": 65536,
              "max_reaction_steps": 3, "min_reaction_steps": 1,
              "minimum_policy": "soft", "hidden_dim": 256, "output_dim": 256,
              "num_layers": 4, "num_heads": 4, "dropout": 0.1, "sampling_tau": 0.9,
              "chemistry": {"max_products": 2}},
    "reward": {"mode": "qed", "scale": 1.0, "step_decay": 1.0, "failure_log_reward": -100.0,
               "docking_scale": 0.1, "qed_scale": 1.0, "objectives": None, "monitor_metrics": []},
    "conditions": {"weights": None, "dirichlet_alpha": 1.5, "beta_min": 16.0,
                   "beta_max": 64.0, "fixed_beta": None, "policy_beta_bounds": [16.0, 64.0]},
    "training": {"iterations": 1000, "batch_size": 64, "lr": 0.0001, "z_lr": 0.001,
                 "lr_decay": 2000.0, "z_lr_decay": 50000.0, "weight_decay": 1e-8,
                 "grad_clip": 10.0, "save_interval": 100, "csv_interval": 100, "csv_keep": 1, "log_interval": 1,
                 "empty_cache_interval": 0},
    "sampling": {"enabled": True, "exploration_phase": 0.1, "balanced_phase": 0.3,
                 "cluster_temp_exploit": 1.0, "cluster_eps_exploit": 0.05,
                 "cluster_temp_explore": 1.5, "cluster_eps_explore": 0.15,
                 "rxn_temp_exploit": 1.0, "rxn_eps_exploit": 0.05,
                 "rxn_temp_explore": 1.5, "rxn_eps_explore": 0.1,
                 "mol_temp_exploit": 1.0, "mol_eps_exploit": 0.05,
                 "mol_temp_explore": 1.0, "mol_eps_explore": 0.05},
    "docking": None,
    "logging": {"docking_mode": "errors", "docking_keep_batches": 20},
}
DOCKING_DEFAULTS = {
    "receptor": None, "reference_ligand": None, "center": None,
    "box_size": [22.5, 22.5, 22.5], "search_mode": "balance", "num_modes": 1,
    "n_workers": 8, "score_property": None, "seed": 1, "timeout": 300.0,
    "executable": "unidocktools", "backend": "pipeline", "engine_executable": "unidock", "score_term": None,
}


def read_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result
    with Path(path).open(encoding="utf-8-sig") as stream:
        return json.load(stream, object_pairs_hook=unique,
                         parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))


def merge(base, override):
    result = deepcopy(base)
    if not isinstance(override, dict):
        raise ValueError("Configuration must be an object")
    for key, value in override.items():
        if key not in base:
            raise ValueError(f"Unknown configuration key: {key}")
        result[key] = merge(base[key], value) if isinstance(base[key], dict) else deepcopy(value)
    return result


def resolve_paths(config, directory):
    config = deepcopy(config)
    for key in ("data_root", "run_dir"):
        if config.get(key) is not None:
            config[key] = str((directory/Path(config[key]).expanduser()).resolve())
    docking = config.get("docking")
    if docking:
        for key in ("receptor", "reference_ligand"):
            if docking.get(key) is not None:
                docking[key] = str((directory/Path(docking[key]).expanduser()).resolve())
        for key in ("executable", "engine_executable"):
            executable = docking.get(key)
            if executable and ("/" in executable or "\\" in executable):
                docking[key] = str((directory/Path(executable).expanduser()).resolve())
    reward = config.get("reward", {})
    for key in ("objectives", "monitor_metrics"):
        for metric in reward.get(key) or []:
            if isinstance(metric, dict) and isinstance(metric.get("files"), dict):
                metric["files"] = {name: str((directory/Path(value).expanduser()).resolve())
                                   for name, value in metric["files"].items()}
    return config


def load_target(path):
    path = Path(path).resolve()
    payload = read_json(path)
    if set(payload) != {"name", "docking"} or not isinstance(payload["name"], str):
        raise ValueError("Target requires exactly name and docking")
    return payload["name"], resolve_paths({"docking": merge(DOCKING_DEFAULTS, payload["docking"])}, path.parent)["docking"]


def load_config(path, *, run_dir=None, target_path=None, validate=True):
    path = Path(path).resolve()
    payload = read_json(path)
    target = payload.pop("target", None)
    if target_path is not None:
        # A CLI target replaces the entire backend, including its reference ligand
        # and score parser; do not inherit fields from the base config's target.
        _, payload["docking"] = load_target(target_path)
    elif target:
        _, docking = load_target(path.parent/target)
        payload["docking"] = merge(docking, payload.get("docking") or {})
    config = resolve_paths(merge(DEFAULTS, payload), path.parent)
    if config["docking"] is not None:
        config["docking"] = merge(DOCKING_DEFAULTS, config["docking"])
    if run_dir is not None:
        config["run_dir"] = str(Path(run_dir).expanduser().resolve())
    return validate_config(config) if validate else config


def number(value, name, *, low=None, high=None, strict=False, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if integer and type(value) is not int:
        raise ValueError(f"{name} must be an integer")
    if low is not None and (value <= low if strict else value < low):
        raise ValueError(f"{name} below allowed range")
    if high is not None and value > high:
        raise ValueError(f"{name} above allowed range")


def validate_config(config, *, require_run=True):
    config = merge(DEFAULTS, config)
    for key in ("data_root", "run_dir"):
        if (key != "run_dir" or require_run) and (not isinstance(config[key], str) or not config[key]):
            raise ValueError(f"{key} is required")
    if not isinstance(config["device"], str) or not config["device"]:
        raise ValueError("device is required")
    number(config["seed"], "seed", low=0, high=2**32-1, integer=True)
    model, reward, cond, train, sampling = (config[k] for k in ("model", "reward", "conditions", "training", "sampling"))
    for key in ("hidden_dim", "output_dim", "num_layers", "num_heads"):
        number(model[key], key, low=1, integer=True)
    for key in ("min_reaction_steps", "max_reaction_steps"):
        number(model[key], key, low=0, integer=True)
    if model["min_reaction_steps"] > model["max_reaction_steps"] or model["pb_mode"] not in {"none", "uniform"}:
        raise ValueError("Invalid reaction limits or unsupported pb_mode")
    number(model["pb_workers"], "pb_workers", low=1, integer=True)
    number(model["pb_cache_size"], "pb_cache_size", low=0, integer=True)
    if model["minimum_policy"] not in {"soft", "strict"}:
        raise ValueError("Invalid minimum_policy")
    for key in ("dropout", "sampling_tau"):
        number(model[key], key, low=0)
        if model[key] >= 1:
            raise ValueError(f"{key} must be < 1")
    chemistry = model["chemistry"]
    number(chemistry["max_products"], "max_products", low=1, integer=True)
    objectives, monitors = reward_specs(reward)
    width = len(objectives)
    for key in ("scale", "docking_scale", "qed_scale", "step_decay"):
        number(reward[key], key, low=0, strict=True)
    if reward["step_decay"] > 1:
        raise ValueError("step_decay must be <= 1")
    number(reward["failure_log_reward"], "failure_log_reward")
    if reward["failure_log_reward"] >= 0:
        raise ValueError("failure_log_reward must be negative")
    number(cond["dirichlet_alpha"], "dirichlet_alpha", low=0, strict=True)
    weights = cond["weights"]
    if weights is not None:
        if not isinstance(weights, list) or len(weights) != width:
            raise ValueError("Weights must match ordered objectives")
        for weight in weights:
            number(weight, "weight", low=0)
        if not math.isclose(sum(weights), 1.0, abs_tol=1e-6):
            raise ValueError("Weights must sum to one")
    for key in ("beta_min", "beta_max"):
        number(cond[key], key, low=0)
    if cond["fixed_beta"] is None:
        if cond["beta_max"] <= cond["beta_min"]:
            raise ValueError("beta_max must exceed beta_min")
        lo, hi = cond["beta_min"], cond["beta_max"]
    else:
        number(cond["fixed_beta"], "fixed_beta", low=0)
        lo = hi = cond["fixed_beta"]
    bounds = cond["policy_beta_bounds"]
    if bounds is not None:
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            raise ValueError("policy_beta_bounds must have two entries or be null")
        for value in bounds:
            number(value, "policy_beta_bounds", low=0)
        if not bounds[0] < bounds[1] or lo < bounds[0] or hi > bounds[1]:
            raise ValueError("Policy beta bounds must contain all sampled betas")
    for key in ("iterations", "batch_size", "save_interval", "log_interval"):
        number(train[key], key, low=1, integer=True)
    number(train["csv_interval"], "csv_interval", low=0, integer=True)
    number(train["empty_cache_interval"], "empty_cache_interval", low=0, integer=True)
    number(train["csv_keep"], "csv_keep", low=1, integer=True)
    for key in ("lr", "z_lr", "lr_decay", "z_lr_decay", "grad_clip"):
        number(train[key], key, low=0, strict=True)
    number(train["weight_decay"], "weight_decay", low=0)
    if config["logging"]["docking_mode"] not in {"errors", "all"}:
        raise ValueError("logging.docking_mode must be errors or all")
    number(config["logging"]["docking_keep_batches"], "docking_keep_batches", low=1, integer=True)
    if type(sampling["enabled"]) is not bool:
        raise ValueError("sampling.enabled must be boolean")
    for key, value in sampling.items():
        if key == "enabled":
            continue
        number(value, key, low=0, strict="temp" in key, high=None if "temp" in key else 1)
    if sampling["exploration_phase"] > sampling["balanced_phase"]:
        raise ValueError("Sampling phases must be ordered")
    if any(spec.scorer == "docking" for spec in objectives + monitors):
        if not isinstance(config["docking"], dict):
            raise ValueError("A docking metric requires docking configuration")
        docking = merge(DOCKING_DEFAULTS, config["docking"])
        for key in ("receptor", "score_property", "executable", "engine_executable"):
            if not isinstance(docking[key], str) or not docking[key].strip():
                raise ValueError(f"docking.{key} is required")
        if docking["center"] is None and not docking["reference_ligand"]:
            raise ValueError("Docking requires center or reference ligand")
        if docking["reference_ligand"] is not None and (
                not isinstance(docking["reference_ligand"], str) or
                Path(docking["reference_ligand"]).suffix.lower() not in {".mol2", ".pdbqt"}):
            raise ValueError("reference_ligand must be a MOL2 or PDBQT path")
        for key in ("center", "box_size"):
            vector = docking[key]
            if key == "center" and vector is None:
                continue
            if not isinstance(vector, list) or len(vector) != 3:
                raise ValueError(f"{key} must contain three numbers")
            for value in vector:
                number(value, key, low=0 if key == "box_size" else None, strict=key == "box_size")
        for key in ("num_modes", "n_workers"):
            number(docking[key], key, low=1, integer=True)
        number(docking["seed"], "docking.seed", low=0, high=2**31-1, integer=True)
        number(docking["timeout"], "timeout", low=0, strict=True)
        if docking["search_mode"] not in {"fast", "balance", "detail"}:
            raise ValueError("Invalid search mode")
        if docking["backend"] not in {"pipeline", "direct"}:
            raise ValueError("Invalid docking backend")
        if docking["backend"] == "direct" and Path(docking["receptor"]).suffix.lower() != ".pdbqt":
            raise ValueError("Direct docking requires a prepared PDBQT receptor")
        if docking["backend"] == "pipeline" and Path(docking["receptor"]).suffix.lower() != ".pdb":
            raise ValueError("Pipeline docking requires a PDB receptor")
        if docking["score_term"] is not None:
            import re
            if not isinstance(docking["score_term"], str) or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", docking["score_term"]):
                raise ValueError("Invalid named score term")
        config["docking"] = docking
    elif config["docking"] is not None:
        raise ValueError("No selected metric uses the supplied docking backend")
    return config
