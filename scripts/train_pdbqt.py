#!/usr/bin/env python3
"""Run training with prepared PDBQT receptors and reference ligands.

Set TARGETS and DATA_ROOT below, then preview the runs with --dry-run.
Relative paths in these settings are resolved from the repository root.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import re
import shutil
import sys


BASE_CONFIG = "configs/train.json"
DATA_ROOT = "outputs/dataset"
OUTPUT_ROOT = "outputs/experiments/pdbqt_01"
STUDY_NAME = "pdbqt_training"

# Set the receptor and reference ligand PDBQT paths for each docking target.
TARGETS = []

GPU_IDS = [0]
PROCESSES_PER_GPU = {0: 1}
REPEATS = 1
BASE_SEED = 1
SEEDS = None

TRAINING = {
    "iterations": 1000,
    "batch_size": 64,
    "lr": 1e-4,
    "z_lr": 1e-3,
    "save_interval": 100,
    "csv_interval": 100,
    "csv_keep": 1,
}
MODEL = {"min_reaction_steps": 1, "max_reaction_steps": 3}
REWARD = {"step_decay": 0.6}
CONDITIONS = {}
SAMPLING = {}
LOGGING = {"docking_mode": "errors", "docking_keep_batches": 20}
DOCKING = {
    "search_mode": "balance",
    "num_modes": 1,
    "n_workers": 8,
    "seed": 1,
    "timeout": 300.0,
}

EXPERIMENTS = [
    {
        "name": "docking_qed",
        "objectives": ["docking", "qed"],
        "monitor_metrics": [],
        "weights": None,
    },
    {
        "name": "docking_only",
        "objectives": ["docking"],
        "monitor_metrics": ["qed"],
        "weights": [1.0],
    },
]

DRY_RUN = True
RESUME = False
MAX_RETRIES = 0

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from molgen.config import DOCKING_DEFAULTS, load_config, merge, resolve_paths
from molgen.experiments.planning import leaves, name, plan_jobs
from molgen.scoring.specs import reward_specs


def settings():
    keys = ("BASE_CONFIG", "DATA_ROOT", "OUTPUT_ROOT", "STUDY_NAME", "TARGETS", "GPU_IDS",
            "PROCESSES_PER_GPU", "REPEATS", "BASE_SEED", "SEEDS", "TRAINING", "MODEL", "REWARD",
            "CONDITIONS", "SAMPLING", "LOGGING", "DOCKING", "EXPERIMENTS", "DRY_RUN", "RESUME", "MAX_RETRIES")
    return deepcopy({key: globals()[key] for key in keys})


def project_path(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("路径必须为非空字符串")
    return (ROOT/Path(value).expanduser()).resolve()


def gpu_id(value):
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError("GPU_IDS 仅支持物理编号或 GPU/MIG UUID")
    value = str(value)
    if not re.fullmatch(r"\d+|GPU-[A-Za-z0-9-]+|MIG-[A-Za-z0-9_/-]+", value):
        raise ValueError(f"无效 GPU 编号：{value}")
    return str(int(value)) if value.isdigit() else value


def resources(configuration):
    from molgen.experiments.launcher import select_gpus, training_slots
    values = configuration["GPU_IDS"]
    if not isinstance(values, list) or not values:
        raise ValueError("GPU_IDS 必须是非空列表")
    gpus = select_gpus(",".join(gpu_id(value) for value in values))
    raw = configuration["PROCESSES_PER_GPU"]
    if not isinstance(raw, dict):
        raise ValueError("PROCESSES_PER_GPU 必须是与 GPU_IDS 对应的字典")
    counts = {}
    for key, count in raw.items():
        key = gpu_id(key)
        if key in counts:
            raise ValueError("PROCESSES_PER_GPU 中有重复 GPU")
        counts[key] = count
    training_slots(gpus, counts)
    if type(configuration["MAX_RETRIES"]) is not int or configuration["MAX_RETRIES"] < 0:
        raise ValueError("MAX_RETRIES 必须是非负整数")
    return gpus, counts


def target_config(target, common):
    required = {"name", "receptor", "ligand", "box_size"}
    if not isinstance(target, dict) or not required <= target.keys() or set(target)-required-{"center", "docking", "metric_overrides"}:
        raise ValueError("靶点需要 name/receptor/ligand/box_size，可选 center/docking/metric_overrides")
    name(target["name"])
    # Geometry, backend and output parser are owned by the target adapter.
    allowed = {"search_mode", "num_modes", "n_workers", "seed", "timeout", "executable", "engine_executable"}
    specific = target.get("docking", {})
    if any(not isinstance(value, dict) or set(value)-allowed for value in (common, specific)):
        raise ValueError("DOCKING/target.docking 只能设置搜索、工作进程、超时、种子和可执行文件")
    receptor, ligand = project_path(target["receptor"]), project_path(target["ligand"])
    if receptor.suffix.lower() != ".pdbqt" or ligand.suffix.lower() != ".pdbqt":
        raise ValueError("本入口的受体和参考配体都必须是 PDBQT")
    if receptor == ligand:
        raise ValueError("受体和参考配体不能是同一个文件")
    docking = {**deepcopy(DOCKING_DEFAULTS), **deepcopy(common), **deepcopy(specific),
               "receptor": str(receptor), "reference_ligand": str(ligand),
               "center": deepcopy(target.get("center")), "box_size": deepcopy(target["box_size"]),
               "backend": "direct", "score_property": "Uni-Dock RESULT", "score_term": "ENERGY"}
    return target["name"], docking


def experiment_config(base, experiment):
    required = {"name", "objectives"}
    if not isinstance(experiment, dict) or not required <= experiment.keys() or set(experiment)-required-{"monitor_metrics", "weights", "overrides"}:
        raise ValueError("实验组需要 name/objectives，可选 monitor_metrics/weights/overrides")
    name(experiment["name"])
    overrides = experiment.get("overrides", {})
    allowed = {"model", "training", "reward", "conditions", "sampling", "logging"}
    if (not isinstance(overrides, dict) or set(overrides)-allowed or
            any(not isinstance(value, dict) for value in overrides.values())):
        raise ValueError("实验 overrides 仅允许 model/training/reward/conditions/sampling/logging")
    reserved = {"reward.objectives", "reward.monitor_metrics", "conditions.weights"}
    if set(leaves(overrides)) & reserved:
        raise ValueError("目标/观察指标/权重请使用实验组的专用字段，不要在 overrides 重复设置")
    config = merge(base, overrides)
    config["reward"].update(objectives=deepcopy(experiment["objectives"]),
                             monitor_metrics=deepcopy(experiment.get("monitor_metrics", [])))
    config["conditions"]["weights"] = deepcopy(experiment.get("weights"))
    reward_specs(config["reward"])
    return config


def apply_metric_overrides(config, overrides):
    if not isinstance(overrides, dict):
        raise ValueError("metric_overrides 必须是指标名到参数配置的字典")
    for metric_name, value in overrides.items():
        if not isinstance(value, dict) or set(value)-{"parameters", "files"}:
            raise ValueError(f"metric_overrides.{metric_name} 仅允许 parameters/files")
        if any(not isinstance(item, dict) for item in value.values()):
            raise ValueError("指标参数和文件配置必须是字典")
    for key in ("objectives", "monitor_metrics"):
        result = []
        for metric in config["reward"][key]:
            metric = {"name": metric} if isinstance(metric, str) else deepcopy(metric)
            for key2, value in overrides.get(metric["name"], {}).items():
                metric[key2] = {**metric.get(key2, {}), **deepcopy(value)}
            result.append(metric)
        config["reward"][key] = result


def make_plan(configuration):
    """Pure configuration expansion; does not read molecules, GPUs or datasets."""
    configuration = deepcopy(configuration)
    name(configuration["STUDY_NAME"])
    for key in ("DRY_RUN", "RESUME"):
        if type(configuration[key]) is not bool:
            raise ValueError(f"{key} 必须是布尔值")
    if configuration["SEEDS"] is None:
        repeats, first = configuration["REPEATS"], configuration["BASE_SEED"]
        if type(repeats) is not int or repeats < 1 or type(first) is not int:
            raise ValueError("REPEATS 必须为正整数，BASE_SEED 必须为整数")
        seeds = list(range(first, first+repeats))
    else:
        seeds = configuration["SEEDS"]
    if not isinstance(seeds, list) or not seeds or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("SEEDS 必须是非空、不重复的合法整数种子列表")
    base = load_config(project_path(configuration["BASE_CONFIG"]), validate=False)
    base["data_root"] = str(project_path(configuration["DATA_ROOT"]))
    base = merge(base, {key.lower(): configuration[key] for key in
                       ("TRAINING", "MODEL", "REWARD", "CONDITIONS", "SAMPLING", "LOGGING")})
    if ("weights" in configuration["CONDITIONS"] or
            set(configuration["REWARD"]) & {"objectives", "monitor_metrics"}):
        raise ValueError("请在 EXPERIMENTS 中设置目标、观察指标和权重")
    targets = configuration["TARGETS"]
    if not isinstance(targets, list):
        raise ValueError("TARGETS 必须是列表")
    target_pairs = [target_config(target, configuration["DOCKING"]) for target in targets]
    if len({pair[0] for pair in target_pairs}) != len(target_pairs):
        raise ValueError("靶点名称不能重复")
    experiments = configuration["EXPERIMENTS"]
    if not isinstance(experiments, list) or not experiments:
        raise ValueError("EXPERIMENTS 必须是非空列表")
    variants = [(experiment, experiment_config(base, experiment)) for experiment in experiments]
    if len({item[0]["name"] for item in variants}) != len(variants):
        raise ValueError("实验组名称不能重复")
    known_metrics = {metric.name for _, config in variants for group in reward_specs(config["reward"]) for metric in group}
    for target in targets:
        overrides = target.get("metric_overrides", {})
        if not isinstance(overrides, dict) or set(overrides)-known_metrics:
            raise ValueError("靶点 metric_overrides 引用了未配置的指标")
    output = project_path(configuration["OUTPUT_ROOT"])
    jobs, signatures = [], set()
    for experiment, config in variants:
        active, monitors = reward_specs(config["reward"])
        needs_docking = any(metric.scorer == "docking" for metric in active+monitors)
        if needs_docking and not target_pairs:
            raise ValueError("Docking requires at least one target in TARGETS.")
        selected_names = {metric.name for metric in active+monitors}
        target_metrics = any(set(target.get("metric_overrides", {})) & selected_names for target in targets)
        # Pure molecule-only jobs are shared unless a target explicitly provides
        # different metric parameters, e.g. its own similarity reference.
        selections = ([(target, (pair[0], pair[1] if needs_docking else None))
                       for target, pair in zip(targets, target_pairs)] if needs_docking or target_metrics
                      else [({}, ("untargeted", None))])
        for target, pair in selections:
            current = deepcopy(config)
            apply_metric_overrides(current, target.get("metric_overrides", {}))
            spec = dict(name=configuration["STUDY_NAME"], seeds=seeds,
                        variants=[dict(name=experiment["name"], overrides={})])
            fragment = plan_jobs(current, spec, directory=ROOT, output_root=output, target_configs=[pair])
            for job in fragment["jobs"]:
                if job["configuration_hash"] in signatures:
                    raise ValueError("多个条目产生了相同训练配置，请删除重复靶点/实验组")
                signatures.add(job["configuration_hash"])
                job["config"]["run_dir"] = str(output/"runs"/job["target"]/job["variant"]/f"seed-{job['seed']}")
                jobs.append(job)
    # Python settings may contain tuples accepted by the configuration layer.
    # Freeze the same canonical representation that JSON/checkpoints will read.
    return json.loads(json.dumps(dict(name=configuration["STUDY_NAME"], output_root=str(output), jobs=jobs), allow_nan=False))


def check_inputs(plan):
    """Cheap preflight; full dataset hash validation remains in each training run."""
    from molgen.common.io import sha256_file
    from molgen.data.bundle import load_bundle
    inputs, data_roots, binaries = set(), set(), set()
    for job in plan["jobs"]:
        config = job["config"]
        data_roots.add(config["data_root"])
        if config["docking"] is not None:
            docking = config["docking"]
            inputs.update((docking["receptor"], docking["reference_ligand"]))
            binaries.update((docking["executable"], docking["engine_executable"]))
        for group in reward_specs(config["reward"]):
            for metric in group:
                inputs.update(metric.files.values())
    for data in sorted(data_roots):
        load_bundle(data, verify_hashes=False)
        inputs.add(str(Path(data)/"manifest.json"))
    for path in sorted(inputs):
        if not Path(path).is_file() or Path(path).stat().st_size == 0:
            raise ValueError(f"输入文件不存在或为空：{path}")
    for binary in sorted(binaries):
        if shutil.which(binary) is None:
            raise ValueError(f"当前环境找不到可执行文件：{binary}")
    plan["input_sha256"] = {path: sha256_file(path) for path in sorted(inputs)}


def preview(plan, gpus, counts):
    return dict(output_root=plan["output_root"], gpu_ids=gpus, processes_per_gpu=counts,
        total_jobs=len(plan["jobs"]), jobs=[dict(id=job["id"], target=job["target"],
        experiment=job["variant"], seed=job["seed"], data_root=job["config"]["data_root"],
        run_dir=job["config"]["run_dir"], training=job["config"]["training"],
        reaction_limits={key: job["config"]["model"][key] for key in ("min_reaction_steps", "max_reaction_steps")},
        reward=job["config"]["reward"], conditions=job["config"]["conditions"],
        docking=job["config"]["docking"]) for job in plan["jobs"]])


def main(argv=None):
    command = argparse.ArgumentParser(description=__doc__)
    mode = command.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Preview the training plan")
    mode.add_argument("--run", action="store_true", help="Start training")
    command.add_argument("--resume", action="store_true", help="Resume the saved runs")
    args = command.parse_args(argv)
    configuration = settings()
    try:
        plan = make_plan(configuration)
        gpus, counts = resources(configuration)
        dry_run = args.dry_run or (configuration["DRY_RUN"] and not args.run)
        if dry_run:
            print(json.dumps(preview(plan, gpus, counts), ensure_ascii=False, indent=2, allow_nan=False))
            print("Use --run to start training.")
            return 0
        check_inputs(plan)
        from molgen.experiments.launcher import launch
        print(f"Starting {len(plan['jobs'])} runs. Processes per GPU: {counts}. Output: {plan['output_root']}", flush=True)
        return launch(plan, gpus=gpus, processes_per_gpu=counts,
                      resume=args.resume or configuration["RESUME"], max_retries=configuration["MAX_RETRIES"])
    except KeyboardInterrupt:
        print("Training interrupted. Use --resume with the same configuration to continue.", file=sys.stderr)
        return 130
    except (ValueError, TypeError, KeyError, OSError, RuntimeError) as error:
        print(f"Training failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
