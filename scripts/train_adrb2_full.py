"""Prepare a building-block library and train one ADRB2 model.

This workflow uses the full filtered library and the 'none' backward mode.
Use --dry-run to inspect the preparation and training settings.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from molgen.common.io import write_json
from molgen.common.locking import FileLock
from molgen.config import DEFAULTS, DOCKING_DEFAULTS, read_json, validate_config
from molgen.data.bundle import load_bundle
from molgen.data.preparation.config import PreparationConfig
from molgen.experiments.summary import training_counts
from molgen.storage.checkpoints import checkpoint_reference
from molgen.storage.identity import fingerprint


PREFLIGHT_CODE = r'''
import json, sys
import numpy, rdkit, faiss, torch, torch_geometric
device = torch.device(sys.argv[1])
if device.type != "cuda" or not torch.cuda.is_available():
    raise RuntimeError("ADRB2 full training requires an available CUDA device")
torch.empty(1, device=device)
print(json.dumps(dict(python=sys.version, numpy=numpy.__version__, rdkit=rdkit.__version__,
    faiss=faiss.__version__, torch=torch.__version__, pyg=torch_geometric.__version__,
    cuda=torch.version.cuda, device=str(device), gpu=torch.cuda.get_device_name(device))))
'''


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def make_plan(args):
    """Build the preparation and training settings for one run."""
    output = args.output
    prep = PreparationConfig(
        input=args.input.expanduser().resolve(),
        templates=(args.templates or ROOT/"assets/reaction_templates.txt").expanduser().resolve(),
        output=output/"dataset", limit=None, seed=42,
        workers=args.workers if args.workers is not None else 4,
        max_cluster_size=1500, kmeans_sample=None, kmeans_iterations=10,
        cluster_threads=1, cluster_representation="mean",
        deduplicate_smiles=False, allow_disconnected=True, keep_work=False,
    ).validate().to_dict()
    train = deepcopy(DEFAULTS)
    train.update(data_root=str(output/"dataset"), run_dir=str(output/"run"),
                 device=args.device or "cuda:0", seed=args.seed if args.seed is not None else 1)
    train["reward"].update(mode="sbdd", step_decay=args.step_decay if args.step_decay is not None else 0.6)
    docking = deepcopy(DOCKING_DEFAULTS)
    docking.update(
        receptor=str((args.receptor or ROOT/"assets/targets/ADRB2/protein.pdb").expanduser().resolve()),
        reference_ligand=str((args.reference_ligand or ROOT/"assets/targets/ADRB2/ligand.mol2").expanduser().resolve()),
        backend="pipeline", score_property="docking_score",
        n_workers=args.docking_workers if args.docking_workers is not None else 8,
    )
    for name in ("receptor", "reference_ligand"):
        path = Path(docking[name])
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing or empty ADRB2 input: {path}")
    if Path(docking["receptor"]).suffix.lower() != ".pdb" or Path(docking["reference_ligand"]).suffix.lower() != ".mol2":
        raise ValueError("This recipe requires a PDB receptor and MOL2 reference ligand")
    train["docking"] = docking
    train = validate_config(train)
    plan = dict(schema_version=1, target="ADRB2", prepare=prep, train=train,
                comparison_notes=[
                    "Preparation uses every building block that passes the input filters.",
                    "This workflow uses the 'none' backward mode.",
                ])
    plan["fingerprint"] = fingerprint(dict(prepare=prep, train=train))
    return plan


def read_plan(output):
    plan = read_json(output/"plan.json")
    if plan.get("schema_version") != 1 or plan.get("target") != "ADRB2":
        raise ValueError("Unsupported workflow plan")
    if plan["fingerprint"] != fingerprint(dict(prepare=plan["prepare"], train=plan["train"])):
        raise ValueError("Saved plan changed. Resume with the original preparation and training settings.")
    if (plan["prepare"]["output"] != str(output/"dataset") or
            plan["train"]["data_root"] != str(output/"dataset") or
            plan["train"]["run_dir"] != str(output/"run")):
        raise ValueError("Workflow moved or paths changed; resume from the original output directory")
    validate_config(plan["train"])
    return plan


def run_stage(name, command, output, report):
    """Log without buffering an entire training run; interrupt the whole process group."""
    log_path = output/"logs"/f"{report['invocation']}-{name}.log"
    entry = dict(name=name, command=command, log=str(log_path), state="running", started_utc=timestamp())
    report["steps"].append(entry)
    report["stage"] = name
    write_json(output/"workflow.json", report)
    print(f"[{name}] {log_path}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, start_new_session=True,
                                   env=dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8"))
        try:
            code = process.wait()
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                pass
            finally:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            entry.update(state="interrupted", exit_code=process.returncode, finished_utc=timestamp())
            raise
    entry.update(state="completed" if code == 0 else "failed", exit_code=code, finished_utc=timestamp())
    write_json(output/"workflow.json", report)
    if code != 0:
        raise RuntimeError(f"{name} exited {code}; see {log_path}")


def execute(plan, output, *, resume, device=None):
    report = dict(state="running", invocation=uuid.uuid4().hex, started_utc=timestamp(), steps=[],
                  resume=resume, plan_fingerprint=plan["fingerprint"], stage="preflight",
                  device=device or plan["train"]["device"],
                  cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
    def stop(signum, frame):
        raise KeyboardInterrupt(f"Workflow received signal {signum}")
    previous = signal.signal(signal.SIGTERM, stop)
    try:
        write_json(output/"workflow.json", report)
        for key in ("executable", "engine_executable"):
            executable = plan["train"]["docking"][key]
            if shutil.which(executable) is None:
                raise RuntimeError(f"Executable unavailable: {executable}")
        run_stage("01_environment", [sys.executable, "-u", "-c", PREFLIGHT_CODE, report["device"]], output, report)
        report["stage"] = "prepare_data"
        dataset = output/"dataset"
        if dataset.exists():
            manifest, _ = load_bundle(dataset, verify_hashes=True)
            if manifest["config"] != plan["prepare"]:
                raise ValueError("Existing dataset was prepared with a different configuration")
            print("Reusing the prepared dataset.", flush=True)
        else:
            run_stage("02_prepare_data", [sys.executable, "-u", str(ROOT/"prepare_data.py"),
                      "--config", str(output/"configs/prepare.json")], output, report)
            manifest = read_json(dataset/"manifest.json")
            if manifest["status"] != "complete" or manifest["config"] != plan["prepare"]:
                raise ValueError("Published dataset does not match the workflow plan")
        report["dataset"] = manifest["summary"]
        report["source_sha256"] = manifest["source_sha256"]
        command = [sys.executable, "-u", str(ROOT/"train.py"), "--config", str(output/"configs/train.json"),
                   "--expect-backend", "pipeline", "--device", report["device"]]
        run = output/"run"
        if (run/"resolved.json").is_file():
            if not resume:
                raise ValueError("Existing training requires --resume")
            checkpoint_reference(run)  # Refuse incomplete initial checkpoint publication.
            command.append("--resume")
        run_stage("03_train", command, output, report)
        report["stage"] = "verify_training"
        status = read_json(run/"status.json")
        _, checkpoint = checkpoint_reference(run)
        expected = plan["train"]["training"]["iterations"]-1
        if status["state"] != "completed" or status["completed_iteration"] != expected or checkpoint["iteration"] != expected:
            raise RuntimeError("Training did not finish the planned iterations")
        if status.get("csv_export", {}).get("error") or not status.get("export_directory"):
            raise RuntimeError("Training completed but final CSV export failed; inspect run/status.json")
        report.update(state="completed", checkpoint=checkpoint, results=training_counts(run),
                      latest_export=read_json(run/"results/latest_export.json"))
        if report["results"]["trained_samples"] != plan["train"]["training"]["iterations"]*plan["train"]["training"]["batch_size"]:
            raise RuntimeError("Trained sample count differs from the planned budget")
    except (Exception, KeyboardInterrupt) as error:
        report.update(state="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                      error=f"{type(error).__name__}: {error}")
        print(report["error"], file=sys.stderr, flush=True)
    finally:
        signal.signal(signal.SIGTERM, previous)
        report["finished_utc"] = timestamp()
        write_json(output/"workflow.json", report)
    print(f"{report['state']}: {output/'workflow.json'}", flush=True)
    return 0 if report["state"] == "completed" else 130 if report["state"] == "interrupted" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Full SDF/CSV BB library; required for a new experiment")
    parser.add_argument("--output", required=True, type=Path, help="Output directory for a new run, or the original directory with --resume")
    parser.add_argument("--device", help="Logical CUDA device; default cuda:0, e.g. cuda:1 when all GPUs are visible")
    parser.add_argument("--templates", type=Path)
    parser.add_argument("--receptor", type=Path)
    parser.add_argument("--reference-ligand", type=Path)
    parser.add_argument("--workers", type=int, help="Workers for feature and role preparation (default 4)")
    parser.add_argument("--docking-workers", type=int, help="Docking workers (default 8)")
    parser.add_argument("--seed", type=int, help="Training seed; default 1. Data seed stays 42")
    parser.add_argument("--step-decay", type=float, choices=[0.5, 0.6, 0.7, 0.8, 1.0], help="Reaction-step discount (default 0.6)")
    parser.add_argument("--resume", action="store_true", help="Reuse completed data and resume the saved training plan")
    parser.add_argument("--dry-run", action="store_true", help="Print the preparation and training plan")
    args = parser.parse_args()
    args.output = args.output.expanduser().resolve()
    if args.resume:
        if any(getattr(args, key) is not None for key in ("input", "templates", "receptor", "reference_ligand", "workers", "docking_workers", "seed", "step_decay")):
            parser.error("--resume uses the saved plan; only --output, --device and --dry-run may accompany it")
        plan = read_plan(args.output)
    else:
        if args.input is None:
            parser.error("A new experiment requires --input")
        if args.output.exists():
            parser.error("Output already exists; use --resume or a new directory")
        plan = make_plan(args)
    if args.dry_run:
        print(json.dumps(dict(plan=plan, execution_device=args.device or plan["train"]["device"]), ensure_ascii=False, indent=2))
        return 0
    if os.name != "posix":
        parser.error("Run real PDB+MOL2 training in the existing Linux/WSL2 environment")
    if not args.resume:
        args.output.mkdir(parents=True, exist_ok=False)
    with FileLock(args.output/".workflow.lock"):
        (args.output/"logs").mkdir(exist_ok=True)
        if not args.resume:
            (args.output/"configs").mkdir()
            write_json(args.output/"plan.json", plan)
            write_json(args.output/"configs/prepare.json", plan["prepare"])
            write_json(args.output/"configs/train.json", plan["train"])
        else:
            # Re-read under the lock and reject drift before any subprocess runs.
            plan = read_plan(args.output)
            for name in ("prepare", "train"):
                if read_json(args.output/"configs"/(name+".json")) != plan[name]:
                    raise ValueError(f"Saved {name} configuration differs from plan.json")
        return execute(plan, args.output, resume=args.resume, device=args.device)


if __name__ == "__main__":
    raise SystemExit(main())
