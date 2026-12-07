"""Reference redocking from MOL2/PDBQT; no training model or BB dataset needed."""
import argparse
import csv
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sys

from molgen.common.io import atomic_open, sha256_file, write_json
from molgen.config import DOCKING_DEFAULTS
from molgen.scoring.inputs import pdbqt_smiles


def load_reference(path):
    from rdkit import Chem
    # Match RLFastDocking's default MOL2 reader, including hydrogen removal.
    molecule = Chem.MolFromMol2File(str(path))
    if molecule is None or not molecule.GetNumAtoms() or not molecule.GetNumConformers():
        raise ValueError("参考 MOL2 无法解析或缺少坐标；请提供训练中用于确定口袋中心的配体")
    smiles = Chem.MolToSmiles(molecule, isomericSmiles=True)
    # Score the same representation used for sampled molecules; the backend
    # regenerates its conformer through predict_details, never the bound pose.
    scored_molecule = Chem.MolFromSmiles(smiles)
    if scored_molecule is None or not smiles:
        raise ValueError("参考配体无法转换为有效 SMILES")
    return smiles, scored_molecule


def engine_options(args):
    direct = args.backend == "direct"
    return dict(receptor=str(args.receptor), reference_ligand=str(args.ligand),
                center=args.center, box_size=args.box_size, search_mode=args.search_mode,
                num_modes=1, n_workers=1, seed=args.seed, timeout=args.timeout,
                executable=args.unidocktools, engine_executable=args.unidock,
                backend=args.backend, device_id=int(args.device.split(":")[1]),
                score_property=args.score_property or ("Uni-Dock RESULT" if direct else "docking_score"),
                score_term=args.score_term or ("ENERGY" if direct and not args.score_property else None),
                log_dir=args.output/"logs")


def score_reference(args):
    # Lazy imports keep --help free from scientific dependencies.
    from molgen.scoring.docking import RLFastDocking
    from molgen.scoring.raw import MolecularScorer
    method = getattr(args, "method", "auto")
    if args.ligand.suffix.lower() == ".mol2":
        if method == "prepared" or getattr(args, "ligand_smiles", None):
            raise ValueError("MOL2 already contains the structure; use method smiles/auto without --ligand-smiles")
        smiles, molecule = load_reference(args.ligand)
        structure_source = "mol2"
    else:
        from rdkit import Chem
        supplied = getattr(args, "ligand_smiles", None)
        smiles = supplied or pdbqt_smiles(args.ligand)
        structure_source = "explicit_smiles" if supplied else "pdbqt_remark" if smiles else "unavailable"
        molecule = Chem.MolFromSmiles(smiles) if smiles else None
        if smiles and (molecule is None or not molecule.GetNumAtoms()):
            raise ValueError("Reference SMILES is invalid; refusing to guess a chemical structure")
        if molecule is not None:
            smiles = Chem.MolToSmiles(molecule, isomericSmiles=True)
    if method == "auto":
        method = "smiles" if molecule is not None else "prepared"
    if method == "smiles" and molecule is None:
        raise ValueError("PDBQT lacks SMILES metadata; provide --ligand-smiles or use --method prepared")
    with RLFastDocking(**engine_options(args)) as engine:
        configuration = engine.configuration
        if method == "smiles":
            row = MolecularScorer(docking=engine)([molecule], batch_id="reference").records[0]
        else:
            from rdkit.Chem import QED
            score = engine.redock_prepared(args.ligand, pose_output=args.output/"docked_reference.pdbqt")
            row = dict(docking=score, qed=QED.qed(molecule) if molecule is not None else None,
                       status="scored" if molecule is not None else "docking_only", error=None)
    return dict(smiles=smiles, docking_configuration=configuration, raw_scores=row,
                measurement="reference_redocking_from_"+method, structure_source=structure_source,
                same_ligand_preparation_as_training=method == "smiles",
                accepted_by_training_reward=(row["status"] == "scored" and
                    row["docking"] is not None and row["docking"] < 0) if method == "smiles" else None)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receptor", dest="receptor", required=True, type=Path, help="PDB or prepared PDBQT receptor")
    parser.add_argument("--ligand", required=True, type=Path, help="Reference MOL2/PDBQT: molecule to score and default box center")
    parser.add_argument("--output", required=True, type=Path, help="New results directory; existing directories are never overwritten")
    parser.add_argument("--backend", choices=["pipeline", "direct"], help="Default inferred from receptor extension")
    parser.add_argument("--method", choices=["auto", "smiles", "prepared"], default="auto",
                        help="auto: training preparation if structure available, otherwise prepared PDBQT redocking")
    parser.add_argument("--ligand-smiles", help="Original structure for a PDBQT lacking REMARK SMILES; supplied by you, not inferred")
    parser.add_argument("--device", default="cuda:0", help="Logical GPU index, respecting CUDA_VISIBLE_DEVICES")
    parser.add_argument("--center", nargs=3, type=float, help="Override center only when training used an explicit center")
    parser.add_argument("--box-size", nargs=3, type=float, default=DOCKING_DEFAULTS["box_size"])
    parser.add_argument("--search-mode", choices=["fast", "balance", "detail"], default=DOCKING_DEFAULTS["search_mode"])
    parser.add_argument("--seed", type=int, default=DOCKING_DEFAULTS["seed"])
    parser.add_argument("--timeout", type=float, default=DOCKING_DEFAULTS["timeout"])
    parser.add_argument("--score-property", help="Default pipeline=docking_score; direct=Uni-Dock RESULT")
    parser.add_argument("--score-term", help="Named energy term; default direct=ENERGY")
    parser.add_argument("--unidocktools", default=DOCKING_DEFAULTS["executable"])
    parser.add_argument("--unidock", default=DOCKING_DEFAULTS["engine_executable"])
    args = parser.parse_args()
    if os.name != "posix":
        parser.error("真实对接请在现有 Linux/WSL2 训练环境执行")
    if not re.fullmatch(r"cuda:\d+", args.device):
        parser.error("--device 须为 cuda:0、cuda:1 等逻辑 GPU 编号")
    for key in ("receptor", "ligand"):
        path = getattr(args, key).expanduser().resolve()
        if not path.is_file() or not path.stat().st_size:
            parser.error(f"输入不存在或为空: {path}")
        setattr(args, key, path)
    if args.ligand.suffix.lower() not in {".mol2", ".pdbqt"}:
        parser.error("--ligand 须为 MOL2 或 PDBQT 文件")
    args.backend = args.backend or ("direct" if args.receptor.suffix.lower() == ".pdbqt" else "pipeline")
    if args.method == "auto":
        args.method = ("smiles" if args.ligand.suffix.lower() == ".mol2" or args.ligand_smiles or
                       pdbqt_smiles(args.ligand) else "prepared")
    if args.method == "prepared" and (args.backend != "direct" or args.ligand.suffix.lower() != ".pdbqt"):
        parser.error("prepared 方法需要 PDBQT 受体和 PDBQT 配体")
    expected = ".pdb" if args.backend == "pipeline" else ".pdbqt"
    if args.receptor.suffix.lower() != expected:
        parser.error(f"{args.backend} 需要 {expected} 受体")
    args.output = args.output.expanduser().resolve()
    if args.output.exists():
        parser.error("--output 必须是新目录，不覆盖之前的结果")
    return args


def main():
    args = arguments()
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(state="running", started_utc=datetime.now(timezone.utc).isoformat(),
                  measurement="reference_redocking_from_"+args.method, original_pose_score=False,
                  center_source="explicit" if args.center is not None else "reference_"+args.ligand.suffix.lower()[1:],
                  receptor=str(args.receptor), ligand=str(args.ligand), device=args.device,
                  cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                  request={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()})
    write_json(args.output/"result.json", report)
    def stop(signum, frame):
        raise KeyboardInterrupt(f"Reference scoring received signal {signum}")
    previous = signal.signal(signal.SIGTERM, stop)
    try:
        for executable in ((args.unidock,) if args.method == "prepared" else (args.unidocktools, args.unidock)):
            if shutil.which(executable) is None:
                raise RuntimeError(f"当前环境找不到 {executable}；脚本不会安装环境")
        versions = {}
        for name in ("rdkit", "numpy"):
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = "unavailable"
        report.update(protein_sha256=sha256_file(args.receptor), ligand_sha256=sha256_file(args.ligand),
                      versions=versions)
        report.update(score_reference(args))
        row = report["raw_scores"]
        summary = dict(smiles=report["smiles"], docking=row["docking"], qed=row["qed"],
                       status=row["status"], error=row["error"],
                       accepted_by_training_reward=report["accepted_by_training_reward"],
                       measurement=report["measurement"], structure_source=report["structure_source"],
                       same_ligand_preparation_as_training=report["same_ligand_preparation_as_training"])
        with atomic_open(args.output/"scores.csv", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary))
            writer.writeheader()
            writer.writerow(summary)
        if row["status"] not in {"scored", "docking_only"}:
            raise RuntimeError(f"Reference scoring failed: {row['error'] or row['status']}")
        report["state"] = "completed"
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    except (Exception, KeyboardInterrupt) as error:
        report.update(state="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                      error=f"{type(error).__name__}: {error}")
        print(report["error"], file=sys.stderr, flush=True)
    finally:
        signal.signal(signal.SIGTERM, previous)
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(args.output/"result.json", report)
    print(f"{report['state']}: {args.output/'result.json'}", flush=True)
    return 0 if report["state"] == "completed" else 130 if report["state"] == "interrupted" else 1


if __name__ == "__main__":
    raise SystemExit(main())
