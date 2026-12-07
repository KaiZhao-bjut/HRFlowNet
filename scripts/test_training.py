"""Run a short training job and verify checkpoint recovery after an interruption."""
import argparse
from contextlib import closing
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sqlite3
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]

PREFLIGHT_CODE = r'''
import json, sys
import numpy, rdkit, faiss, torch, torch_geometric
from rdkit import Chem
from rdkit.Chem import QED
device = torch.device(sys.argv[1])
if device.type == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("CUDA requested but unavailable")
x = torch.randn(16, 16, device=device, requires_grad=True)
(x @ x).sum().backward()
assert torch.isfinite(x.grad).all()
if device.type == "cuda":
    torch.cuda.synchronize(device)
data = numpy.arange(32, dtype=numpy.float32).reshape(8, 4)
index = faiss.IndexFlatL2(4)
index.add(data)
assert int(index.search(data[:1], 1)[1][0, 0]) == 0
assert 0 <= QED.qed(Chem.MolFromSmiles("CCO")) <= 1
print(json.dumps(dict(python=sys.version, numpy=numpy.__version__, rdkit=rdkit.__version__,
                     faiss=faiss.__version__, torch=torch.__version__, pyg=torch_geometric.__version__,
                     device=str(device), cuda=torch.version.cuda,
                     gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None)))
'''

INTERRUPT_CODE = r'''
import json, sys
from pathlib import Path
from unittest.mock import patch
import train
from molgen.storage.results import ResultStore
config, marker = sys.argv[1:]
original = ResultStore.export
interrupted = False
def export_then_interrupt(store, *args, **kwargs):
    global interrupted
    directory = original(store, *args, **kwargs)
    if kwargs.get("reason") == "periodic" and not interrupted:
        interrupted = True
        Path(marker).write_text(json.dumps(dict(directory=str(directory),
            completed_iteration=kwargs["completed_iteration"])), encoding="utf-8")
        raise KeyboardInterrupt("Smoke test: intentional interruption after durable CSV/checkpoint")
    return directory
sys.argv = ["train.py", "--config", config]
try:
    with patch.object(ResultStore, "export", new=export_then_interrupt):
        result = train.main()
        if result == 130:
            raise SystemExit(130)
except KeyboardInterrupt:
    raise SystemExit(130)
raise RuntimeError("Expected interruption was not reached")
'''

BUNDLE_CHECK_CODE = r'''
import json, sys
from molgen.data.bundle import load_bundle
manifest, paths = load_bundle(sys.argv[1], verify_hashes=True)
assert manifest["summary"]["molecules"] > 0
assert manifest["summary"]["clusters"] > 0
print(json.dumps(manifest["summary"]))
'''


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stop_process(process):
    """Reap the child and its Linux process group on timeout or user interruption."""
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    elif process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
    finally:
        if os.name == "posix":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.wait()


def check_checkpoint(run, expected_iteration):
    directory = run / "checkpoints"
    pointer = read_json(directory / "latest.json")
    require(pointer["iteration"] == expected_iteration, "检查点轮数不符合预期")
    name = pointer["file"]
    require(Path(name).name == name, "检查点文件名越界")
    require(sha256(directory / name) == pointer["sha256"], "检查点哈希不匹配")
    require(len(list(directory.glob("iteration-*.pt"))) == 1, "应只保留最新一份训练检查点")
    return pointer


def check_export(directory, expected_rows, reason):
    manifest = read_json(directory / "manifest.json")
    require(manifest["reason"] == reason, "CSV 导出原因不符合预期")
    require(manifest.get("detail") == "light", "自动导出应使用轻量样本 CSV")
    require(not any((directory/name).exists() for name in ("unique_molecules.csv", "best_routes.csv", "top_molecules.csv")),
            "自动导出不应生成分析排名表")
    with (directory / "samples.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"smiles", "iteration", "phase", "docking", "qed", "status"}
        require(required.issubset(reader.fieldnames or []), "CSV 列不完整")
        require(not {"raw_scores", "action_records", "trajectory"}.intersection(reader.fieldnames or []),
                "轻量 CSV 不应重复导出详细 JSON/路线")
        count = sum(1 for _ in reader)
    require(count == expected_rows, f"CSV 样本数错误: {count}, 预期 {expected_rows}")
    return dict(directory=str(directory), samples=count, reason=reason)


def latest_export(run):
    directory = (run / "results" / read_json(run / "results/latest_export.json")["directory"]).resolve()
    require(directory.is_relative_to(run / "results/exports"), "CSV 指针越界")
    return directory


def check_finished(run, args):
    status = read_json(run / "status.json")
    require(status["state"] == "completed", "续训未完成")
    require(status["completed_iteration"] == args.iterations - 1, "最终轮数错误")
    require(status.get("csv_export", {}).get("error") is None, "最终 CSV 导出失败")
    checkpoint = check_checkpoint(run, args.iterations - 1)
    export = check_export(latest_export(run), args.iterations * args.batch_size, "completed")
    database = run / "results/molecules.sqlite"
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        require(db.execute("PRAGMA quick_check").fetchone()[0] == "ok", "结果库完整性检查失败")
        batches = db.execute("SELECT iteration, phase, metrics FROM batches ORDER BY iteration").fetchall()
        require([row[0] for row in batches] == list(range(args.iterations)), "续训有遗漏或重复的训练批次")
        require(all(row[1] == "trained" for row in batches), "存在未完成的批次")
        sessions = db.execute("SELECT COUNT(DISTINCT session) FROM batches").fetchone()[0]
        require(sessions == 2, "未观察到中断前和恢复后的两个训练会话")
        losses = [json.loads(row[2])["loss"] for row in batches]
        require(all(math.isfinite(loss) for loss in losses), "训练 loss 存在非有限值")
        require(any(loss != 0 for loss in losses), "全部 loss 为零，未验证实际更新路径")
        total, scored = db.execute("SELECT COUNT(*), SUM(status='scored') FROM samples").fetchone()
        failures = dict(db.execute("SELECT COALESCE(generation_error,error,status), COUNT(*) FROM samples "
                                   "WHERE status!='scored' GROUP BY COALESCE(generation_error,error,status)"))
        require(total == args.iterations * args.batch_size, "数据库样本数错误")
        require((scored or 0) > 0, "没有成功评分分子；请检查 logs、输入与模板覆盖，或增加 --limit/--batch-size。失败统计: " + json.dumps(failures, ensure_ascii=False))
        values = db.execute("SELECT qed,docking FROM samples WHERE status='scored'").fetchall()
        reacted = db.execute("SELECT COUNT(*) FROM samples WHERE status='scored' AND reaction_count>0").fetchone()[0]
        require(reacted > 0, "未得到经过至少一次反应且评分成功的分子；请补充能互相反应的切块或增加测试采样量")
        require(all(qed is not None and math.isfinite(qed) and 0 <= qed <= 1 for qed, _ in values), "QED 无效")
        if args.backend != "qed":
            require(all(dock is not None and math.isfinite(dock) and dock < 0 for _, dock in values), "成功记录缺少有效对接分数")
    return dict(checkpoint=checkpoint, export=export, total_samples=total, scored_samples=scored, reacted_scored_samples=reacted,
                failures=failures, losses=losses, training_sessions=sessions)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Building-block SDF or CSV to prepare for this test")
    source.add_argument("--data-root", type=Path, help="Prepared dataset directory containing manifest.json")
    parser.add_argument("--output", required=True, type=Path, help="New directory for test results")
    parser.add_argument("--templates", type=Path, default=ROOT / "assets/reaction_templates.txt")
    parser.add_argument("--backend", choices=["pipeline", "direct", "qed"], default="pipeline")
    parser.add_argument("--receptor", type=Path, help="PDB receptor for the pipeline backend, prepared PDBQT for direct")
    parser.add_argument("--reference-ligand", type=Path)
    parser.add_argument("--center", nargs=3, type=float)
    parser.add_argument("--box-size", nargs=3, type=float, default=[22.5, 22.5, 22.5])
    parser.add_argument("--score-property", help="Output property to read (pipeline: docking_score, direct: Uni-Dock RESULT)")
    parser.add_argument("--score-term", help="Energy term within the selected property (ENERGY for the default direct output)")
    parser.add_argument("--unidocktools", default="unidocktools")
    parser.add_argument("--unidock", default="unidock")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smiles-column", default="SMILES")
    parser.add_argument("--id-column", default="mol_id")
    parser.add_argument("--limit", type=int, default=1000, help="Building blocks to select from the input (0 for all)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-cluster-size", type=int, default=32, help="Maximum building blocks per cluster")
    parser.add_argument("--iterations", type=int, default=3, help="Training updates (at least two to test resumption)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=3600, help="Timeout in seconds for each stage")
    parser.add_argument("--docking-timeout", type=float, default=300)
    parser.add_argument("--run-unit-tests", action="store_true", help="Run the unit tests before training")
    args = parser.parse_args()
    if args.data_root is not None:
        args.data_root = args.data_root.expanduser().resolve()
        if not args.data_root.is_dir() or not (args.data_root / "manifest.json").is_file():
            parser.error("--data-root 需要包含 manifest.json 的完整数据目录")
    for key in ("input", "templates", "receptor", "reference_ligand"):
        value = getattr(args, key)
        if value is not None:
            value = value.expanduser().resolve()
            if not value.is_file() or value.stat().st_size == 0:
                parser.error(f"文件不存在或为空: {key}={value}")
            setattr(args, key, value)
    args.output = args.output.expanduser().resolve()
    if args.output.exists():
        parser.error("--output 必须是不存在的新目录，不覆盖已有测试或训练")
    if args.input is not None and args.input.suffix.lower() not in {".sdf", ".csv"}:
        parser.error("--input 仅支持 .sdf 或 .csv")
    if args.iterations < 2 or min(args.batch_size, args.workers, args.max_cluster_size) < 1 or args.limit < 0:
        parser.error("iterations >= 2，batch-size/workers/max-cluster-size >= 1，limit >= 0")
    if any(not math.isfinite(x) or x <= 0 for x in [args.timeout, args.docking_timeout, *args.box_size]):
        parser.error("超时和盒子尺寸须为有限正数")
    if args.center and not all(math.isfinite(x) for x in args.center):
        parser.error("口袋中心须为有限坐标")
    if args.backend != "qed":
        if os.name != "posix":
            parser.error("真实 Uni-Dock 测试请在 Linux/WSL2 中执行；Windows 可使用 --backend qed --device cpu")
        suffix = ".pdb" if args.backend == "pipeline" else ".pdbqt"
        if args.receptor is None or args.receptor.suffix.lower() != suffix:
            parser.error(f"{args.backend} 需要 --receptor {suffix} 文件")
        if args.backend == "pipeline" and args.reference_ligand is None:
            parser.error("pipeline 需要 --reference-ligand")
        if args.center is None and args.reference_ligand is None:
            parser.error("direct 需要 --center X Y Z 或 --reference-ligand")
    elif args.receptor or args.reference_ligand or args.center or args.score_property or args.score_term:
        parser.error("qed 测试不接受对接输入；需要真实对接请选择 pipeline/direct")
    return args


def main():
    args = arguments()
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    for name in ("configs", "logs"):
        (output / name).mkdir()
    report_path = output / "report.json"
    report = dict(state="running", started_utc=datetime.now(timezone.utc).isoformat(),
                  backend=args.backend, python=sys.executable, device=args.device,
                  cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                  output=str(output), steps=[], coverage="受控完整批次边界中断；不模拟断电或 SIGKILL")
    current = "setup"

    def stage(name, command, expected_code=0):
        nonlocal current
        current = name
        log_path = output / "logs" / (name + ".log")
        entry = dict(name=name, command=command, log=str(log_path), state="running")
        report["steps"].append(entry)
        write_json(report_path, report)
        print(f"[{name}] {log_path}", flush=True)
        begin = time.monotonic()
        with log_path.open("w", encoding="utf-8") as log:
            env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=os.name == "posix")
            try:
                code = process.wait(timeout=args.timeout)
            except BaseException:
                stop_process(process)
                entry.update(state="failed", seconds=time.monotonic()-begin, exit_code=process.returncode)
                raise
        entry.update(state="passed" if code == expected_code else "failed", seconds=time.monotonic()-begin, exit_code=code)
        write_json(report_path, report)
        require(code == expected_code, f"阶段 {name} 退出码 {code}，预期 {expected_code}；查看 {log_path}")

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Smoke coordinator received signal {signum}")

    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        write_json(report_path, report)
        if args.backend != "qed":
            for key in ("unidocktools", "unidock"):
                binary = shutil.which(getattr(args, key))
                require(binary is not None, f"Executable unavailable: {key}")
                setattr(args, key, str(Path(binary).resolve()))
        stage("01_environment", [sys.executable, "-u", "-c", PREFLIGHT_CODE, args.device])
        if args.run_unit_tests:
            stage("02_unit_tests", [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"])
        dataset = args.data_root or output / "dataset"
        if args.data_root is None:
            prep = read_json(ROOT / "configs/prepare.json")
            prep.update(input=str(args.input), templates=str(args.templates), output=str(dataset),
                        limit=args.limit or None, workers=args.workers, max_cluster_size=args.max_cluster_size,
                        smiles_column=args.smiles_column, id_column=args.id_column)
            write_json(output / "configs/prepare.json", prep)
            stage("03_prepare_data", [sys.executable, "-u", str(ROOT / "prepare_data.py"), "--config", str(output / "configs/prepare.json")])
        else:
            report["steps"].append(dict(name="03_prepare_data", state="skipped",
                reason="Reusing an existing published dataset; hashes are checked in stage 04", data_root=str(dataset)))
            write_json(report_path, report)
            print(f"[03_prepare_data] Reusing prepared dataset: {dataset}", flush=True)
        stage("04_validate_bundle", [sys.executable, "-u", "-c", BUNDLE_CHECK_CODE, str(dataset)])
        report["data_root"] = str(dataset)
        report["dataset"] = read_json(dataset / "manifest.json")["summary"]
        run = output / "run"
        config = read_json(ROOT / "configs/train.json")
        config.pop("target", None)
        config.update(data_root=str(dataset), run_dir=str(run), device=args.device, docking=None)
        config["reward"]["mode"] = "qed" if args.backend == "qed" else "sbdd"
        config["training"].update(iterations=args.iterations, batch_size=args.batch_size, save_interval=1, csv_interval=1, csv_keep=2, log_interval=1)
        if args.backend != "qed":
            default_property = "docking_score" if args.backend == "pipeline" else "Uni-Dock RESULT"
            config["docking"] = dict(backend=args.backend, receptor=str(args.receptor),
                reference_ligand=str(args.reference_ligand) if args.reference_ligand else None,
                center=args.center, box_size=args.box_size, n_workers=args.workers,
                score_property=args.score_property or default_property,
                score_term=args.score_term or ("ENERGY" if args.backend == "direct" and not args.score_property else None),
                executable=args.unidocktools, engine_executable=args.unidock, timeout=args.docking_timeout)
        config_path = output / "configs/train.json"
        write_json(config_path, config)
        stage("05_train_config", [sys.executable, "-u", str(ROOT / "train.py"), "--config", str(config_path), "--dry-run"])
        marker = output / "interrupt_observed.json"
        stage("06_train_until_interruption", [sys.executable, "-u", "-c", INTERRUPT_CODE, str(config_path), str(marker)], expected_code=130)
        current = "07_verify_interruption"
        observed = read_json(marker)
        require(observed["completed_iteration"] == 0, "未在第一轮边界中断")
        require(read_json(run / "status.json")["state"] == "interrupted", "训练未记录受控中断")
        report["first_checkpoint"] = check_checkpoint(run, 0)
        report["periodic_export"] = check_export(Path(observed["directory"]), args.batch_size, "periodic")
        report["interrupted_export"] = check_export(latest_export(run), args.batch_size, "interrupted")
        stage("09_resume", [sys.executable, "-u", str(ROOT / "train.py"), "--config", str(run / "resolved.json"), "--resume"])
        current = "10_verify_results"
        report["results"] = check_finished(run, args)
        report["state"] = "passed"
        report["scope"] = ("Verified the supplied dataset" if args.data_root is not None else "Prepared and verified the dataset") + ", trained, checked CSV output, and resumed from the interrupted run."
    except (Exception, KeyboardInterrupt) as error:
        report.update(state="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                      failed_stage=current, error=f"{type(error).__name__}: {error}")
        print(report["error"], file=sys.stderr, flush=True)
    finally:
        signal.signal(signal.SIGTERM, previous)
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(report_path, report)
    print(f"{report['state']}: {report_path}", flush=True)
    return 0 if report["state"] == "passed" else 130 if report["state"] == "interrupted" else 1


if __name__ == "__main__":
    raise SystemExit(main())
