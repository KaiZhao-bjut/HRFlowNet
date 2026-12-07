"""Single training and batch planning share one user-facing command."""
import argparse
from copy import deepcopy
import json
import sys
from pathlib import Path
from molgen.config import DOCKING_DEFAULTS, load_config, resolve_paths, validate_config
from molgen.experiments.planning import expand_study, override_path, plan_jobs
from molgen.scoring.specs import reward_specs


FIELDS = {"min_reactions": "model.min_reaction_steps", "max_reactions": "model.max_reaction_steps",
          "step_decay": "reward.step_decay",
          **{k: "training."+k for k in ("iterations", "batch_size", "save_interval", "csv_interval", "csv_keep")}}


def assignments(items, *, lists=False):
    result = {}
    for item in items:
        key, separator, raw = item.partition("=")
        if not separator or key in result:
            raise ValueError("Use unique section.field=JSON assignments")
        value = json.loads(raw, parse_constant=lambda v: (_ for _ in ()).throw(ValueError(v)))
        if lists and (not isinstance(value, list) or not value):
            raise ValueError("--sweep requires a nonempty JSON list")
        if key in {"docking.receptor", "docking.reference_ligand", "docking.executable", "docking.engine_executable"}:
            raise ValueError("Use target JSON files for docking paths/executables")
        result[key] = value
    return result


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    source = result.add_mutually_exclusive_group()
    source.add_argument("--config", help="Training JSON; default configs/train.json")
    source.add_argument("--study", help="Batch recipe JSON; cannot be combined with single-run overrides")
    target = result.add_mutually_exclusive_group()
    target.add_argument("--target", help="One target JSON; replaces the complete docking configuration")
    target.add_argument("--targets", nargs="+", help="Target JSON path list; independent model per target")
    result.add_argument("--receptor", type=Path, help="PDB (pipeline) or prepared PDBQT (direct)")
    result.add_argument("--reference-ligand", type=Path, help="MOL2 or PDBQT coordinates for the box")
    result.add_argument("--backend", choices=["pipeline", "direct"])
    result.add_argument("--center", nargs=3, type=float)
    result.add_argument("--box-size", nargs=3, type=float)
    result.add_argument("--run-dir", "--output", dest="run_dir", help="Single-run output directory")
    result.add_argument("--output-root", help="CLI batch output; or override a study output root")
    result.add_argument("--data-root", type=Path)
    result.add_argument("--device", help="Single-run logical device, e.g. cuda:1")
    result.add_argument("--gpus", help="Batch physical GPU IDs/UUIDs; comma-separated")
    result.add_argument("--seed", type=int, help="Single-run seed or first paired repeat seed")
    result.add_argument("--objectives", nargs="+", help="Ordered objective names; replaces reward preset (e.g. docking qed)")
    result.add_argument("--monitor-metrics", nargs="*", help="Metrics to record without optimizing; an empty list disables monitors")
    result.add_argument("--repeats", type=int, help="Paired seeds seed, seed+1, ... across targets/sweeps")
    for key in FIELDS:
        result.add_argument("--"+key.replace("_", "-"), type=float if key == "step_decay" else int)
    result.add_argument("--set", dest="settings", action="append", default=[], metavar="FIELD=JSON")
    result.add_argument("--sweep", action="append", default=[], metavar="FIELD=JSON_LIST")
    result.add_argument("--expect-backend", choices=["pipeline", "direct"])
    result.add_argument("--max-retries", type=int, default=0)
    result.add_argument("--resume", action="store_true")
    result.add_argument("--dry-run", action="store_true", help="Validate/print only; no scientific imports/output writes")
    return result


def resolve_request(args):
    """Return (single configuration, batch plan), without data/GPU/model access."""
    if args.max_retries < 0:
        raise ValueError("--max-retries must be nonnegative")
    if args.study:
        allowed = {"study", "output_root", "gpus", "max_retries", "resume", "dry_run"}
        if args.monitor_metrics is not None or any(value is not None and value != [] for key, value in vars(args).items() if key not in allowed):
            raise ValueError("With --study, put training/target/seed overrides in the recipe JSON")
        return None, expand_study(args.study, output_root=args.output_root)
    batch = args.targets is not None or args.repeats is not None or bool(args.sweep)
    if batch and (args.device is not None or args.run_dir is not None):
        raise ValueError("Batch jobs use --gpus and --output-root; single jobs use --device and --run-dir")
    if not batch and (args.gpus is not None or args.output_root is not None or args.max_retries):
        raise ValueError("Use --repeats/--targets/--sweep for batch scheduling options")
    if args.targets and any(v is not None for v in (args.receptor, args.reference_ligand, args.backend, args.center, args.box_size, args.expect_backend)):
        raise ValueError("Put per-target docking settings in --targets JSON files")
    path = args.config or Path(__file__).resolve().parents[2]/"configs/train.json"
    config = load_config(path, run_dir=args.run_dir, target_path=args.target, validate=False)
    for key in ("device", "seed"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    if args.data_root is not None:
        config["data_root"] = str(args.data_root.expanduser().resolve())
    explicit = {field: getattr(args, option) for option, field in FIELDS.items() if getattr(args, option) is not None}
    for option in ("objectives", "monitor_metrics"):
        if getattr(args, option) is not None:
            explicit["reward."+option] = getattr(args, option)
    if any(v is not None for v in (args.receptor, args.reference_ligand, args.backend, args.center, args.box_size)):
        docking = deepcopy(config["docking"] or DOCKING_DEFAULTS)
        config["reward"]["mode"] = "sbdd"
        if args.receptor is not None:
            docking["receptor"] = str(args.receptor.expanduser().resolve())
            # A new receptor must not silently reuse a different target's box.
            docking.update(reference_ligand=None, center=None)
        if args.backend is not None or args.receptor is not None:
            docking["backend"] = args.backend or ("direct" if args.receptor.suffix.lower() == ".pdbqt" else "pipeline")
            direct = docking["backend"] == "direct"
            docking.update(score_property="Uni-Dock RESULT" if direct else "docking_score", score_term="ENERGY" if direct else None)
        if args.reference_ligand is not None:
            docking.update(reference_ligand=str(args.reference_ligand.expanduser().resolve()), center=None)
        for key in ("center", "box_size"):
            if getattr(args, key) is not None:
                docking[key] = getattr(args, key)
        config["docking"] = docking
    settings, grid = assignments(args.settings), assignments(args.sweep, lists=True)
    if set(explicit) & set(settings) or (set(explicit) | set(settings)) & set(grid):
        raise ValueError("A parameter cannot occur in multiple named/--set/--sweep options")
    if args.targets and any(k.startswith("docking.") for k in settings):
        raise ValueError("Put docking overrides in target files when using --targets")
    for key, value in {**explicit, **settings}.items():
        override_path(config, key, value)
    if args.objectives is not None or args.monitor_metrics is not None:
        active, monitors = reward_specs(config["reward"])
        if not any(spec.scorer == "docking" for spec in active + monitors):
            if any(v is not None for v in (args.receptor, args.reference_ligand, args.backend, args.center, args.box_size)):
                raise ValueError("Docking input provided but no selected metric uses docking")
            config["docking"] = None
    if args.expect_backend is not None and (config["docking"] is None or config["docking"]["backend"] != args.expect_backend):
        raise ValueError("Requested docking backend does not match configuration")
    if not batch:
        return validate_config(resolve_paths(config, Path.cwd())), None
    if not args.output_root:
        raise ValueError("CLI batch jobs require --output-root")
    repeats = args.repeats if args.repeats is not None else 1
    if repeats < 1:
        raise ValueError("--repeats must be positive")
    spec = dict(name="training", targets=args.targets or [None],
                seeds=list(range(config["seed"], config["seed"]+repeats)), grid=grid)
    return None, plan_jobs(config, spec, directory=Path.cwd(), output_root=args.output_root)


def main(argv=None):
    command = parser()
    args = command.parse_args(argv)
    try:
        config, plan = resolve_request(args)
    except (ValueError, OSError, TypeError) as error:
        command.error(str(error))
    if args.dry_run:
        print(json.dumps(plan if plan is not None else config, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    if plan is not None:
        from molgen.experiments.launcher import launch, select_gpus
        return launch(plan, gpus=select_gpus(args.gpus), resume=args.resume, max_retries=args.max_retries)
    from molgen.training.runner import run_training
    try:
        run_training(config, resume=args.resume)
    except KeyboardInterrupt:
        print("训练已中断；可从最近的有效检查点恢复。", file=sys.stderr, flush=True)
        return 130
    except Exception as error:
        diagnostic = Path(config["run_dir"])/"logs/runtime.log"
        if diagnostic.is_file():
            brief = str(error).splitlines()[0] if str(error) else type(error).__name__
            print(f"训练失败：{brief}\n详细诊断：{diagnostic}", file=sys.stderr, flush=True)
        else:
            raise
        return 1
    return 0
