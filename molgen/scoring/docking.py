"""Uni-Dock adapter with named score fields and explicit batch failures.

CLI flags follow the project's original backend contract. Verify them against
the installed Uni-Dock version on the execution machine before a real run.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import importlib.metadata
import re
from molgen.common.io import sha256_file
from molgen.common.backend_logs import BackendLogs
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import uuid

from rdkit import Chem
from rdkit.Chem import AllChem


class DockingError(RuntimeError):
    """Backend-wide failure; do not turn this into a successful zero score."""


class MissingScoreProperty(ValueError):
    """A valid pose lacks the requested field; aggregate before classifying globally."""


@dataclass(frozen=True)
class DockingResult:
    score: float | None
    status: str
    error: str | None = None


def _triple(values, *, positive=False):
    result = tuple(float(v) for v in values)
    if len(result) != 3 or any(not math.isfinite(v) or (positive and v <= 0) for v in result):
        raise ValueError("中心/盒子须包含三个有限值，盒子尺寸须为正")
    return result


class RLFastDocking:
    def __init__(self, receptor, reference_ligand=None, center=None,
                 box_size=(22.5, 22.5, 22.5), search_mode="balance", num_modes=1,
                 n_workers=None, verbose=False, device_id=None, *, score_property,
                 seed=1, timeout=300, executable="unidocktools", log_dir=None,
                 backend="pipeline", engine_executable="unidock", score_term=None,
                 log_mode="errors", log_keep_batches=20):
        self.protein_file = Path(receptor).expanduser().resolve()
        if not self.protein_file.is_file():
            raise FileNotFoundError(self.protein_file)
        if not isinstance(score_property, str) or not score_property.strip():
            raise ValueError("请显式指定后端 SDF 的分数字段 score_property")
        if score_property.startswith("REPLACE_"):
            raise ValueError("Replace the score_property example with the verified backend SDF property name")
        if backend not in {"pipeline", "direct"}:
            raise ValueError("backend must be pipeline or direct")
        if backend == "direct" and self.protein_file.suffix.lower() != ".pdbqt":
            raise ValueError("The direct backend requires a prepared PDBQT receptor")
        if score_term is not None and (not isinstance(score_term, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", score_term)):
            raise ValueError("Invalid named score term")
        self.backend, self.engine_executable, self.score_term = backend, engine_executable, score_term
        if type(num_modes) is not int or num_modes < 1 or type(seed) is not int or not 0 <= seed < 2**31:
            raise ValueError("num_modes 或 seed 无效")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout 须为有限正数")
        self.n_workers = n_workers if n_workers is not None else max(1, (os.cpu_count() or 1) - 1)
        if type(self.n_workers) is not int or self.n_workers < 1:
            raise ValueError("n_workers 须为正整数")
        if center is None:
            if reference_ligand is None:
                raise ValueError("须指定 center 或 reference_ligand")
            from molgen.scoring.inputs import reference_center
            center = reference_center(reference_ligand)
        self.center, self.box_size = _triple(center), _triple(box_size, positive=True)
        self.device_id, self.search_mode, self.num_modes = device_id, search_mode, num_modes
        self.score_property, self.seed, self.timeout = score_property, seed, timeout
        self.executable, self.verbose = executable, verbose
        binaries = {"tools": executable}
        if backend == "direct":
            binaries["engine"] = engine_executable
        self._backend_identity = {}
        for name, binary in binaries.items():
            resolved = shutil.which(binary)
            self._backend_identity[name] = sha256_file(resolved) if resolved else None
        try:
            self._backend_identity["unidock_tools_version"] = importlib.metadata.version("unidock_tools")
        except importlib.metadata.PackageNotFoundError:
            self._backend_identity["unidock_tools_version"] = "unavailable"
        self.log_dir = Path(log_dir).resolve() if log_dir is not None else None
        self._logs = BackendLogs(self.log_dir, mode=log_mode, keep_batches=log_keep_batches)
        self._environment = self._device_environment()
        self._temporary = tempfile.TemporaryDirectory(prefix="molecular_docking_")
        self.work_dir = Path(self._temporary.name)
        self.stats = dict(total_batches=0, total_molecules=0, conf_failures=0, dock_failures=0, backend_failures=0)

    @property
    def configuration(self):
        return dict(protein_sha256=sha256_file(self.protein_file), center=list(self.center),
                    box_size=list(self.box_size), search_mode=self.search_mode, num_modes=self.num_modes,
                    score_property=self.score_property, seed=self.seed, timeout=self.timeout,
                    executable=self.executable, backend=self.backend, engine_executable=self.engine_executable,
                    score_term=self.score_term,
                    backend_identity=dict(self._backend_identity),
                    direct_contract=dict(scoring="vina", energy_range=3, refine_step=3, keep_nonpolar_H=True)
                    if self.backend == "direct" else None)

    def _device_environment(self):
        env = os.environ.copy()
        if self.device_id is None:
            return env
        if type(self.device_id) is not int or self.device_id < 0:
            raise ValueError("device_id 为当前可见 GPU 列表中的非负索引")
        visible = env.get("CUDA_VISIBLE_DEVICES")
        if visible is not None:
            devices = [d.strip() for d in visible.split(",") if d.strip() and d.strip() != "-1"]
            if self.device_id >= len(devices):
                raise ValueError("device_id 超出 CUDA_VISIBLE_DEVICES 的范围")
            env["CUDA_VISIBLE_DEVICES"] = devices[self.device_id]
        else:
            env["CUDA_VISIBLE_DEVICES"] = str(self.device_id)
        return env

    def _conformer(self, task):
        index, smiles, directory = task
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return index, None, "invalid_smiles"
            mol = Chem.AddHs(mol)
            params = AllChem.srETKDGv3()
            params.randomSeed = self.seed
            code = AllChem.EmbedMolecule(mol, params)
            if code < 0 or not mol.GetNumConformers():
                return index, None, "embedding_failed"
            mol = Chem.RemoveHs(mol)
            path = directory / f"{index}.sdf"
            with Chem.SDWriter(str(path)) as writer:
                writer.write(mol)
            return index, path, None
        except (ValueError, RuntimeError) as error:
            return index, None, f"{type(error).__name__}: {error}"

    def _read_score(self, path):
        # Both original backends used the first pose. Do not select a different
        # training reward by minimizing scores over additional poses.
        supplier = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=False)
        for molecule in supplier:
            if molecule is None:
                raise ValueError("后端 SDF 含无效分子")
            if not molecule.HasProp(self.score_property):
                raise MissingScoreProperty(f"SDF 缺少分数字段 {self.score_property!r}")
            raw = molecule.GetProp(self.score_property)
            if self.score_term is not None:
                match = re.search(r"(?:^|\s)" + re.escape(self.score_term) + r"\s*=\s*([^\s]+)", raw)
                if match is None:
                    raise MissingScoreProperty(f"Property {self.score_property!r} lacks {self.score_term}")
                raw = match.group(1)
            value = float(raw)
            if not math.isfinite(value):
                raise ValueError("对接分数含 NaN/Inf")
            return value
        raise ValueError("后端 SDF 为空")

    def _run_command(self, command, root, batch_id, stage):
        log_path = root / f"{stage}.log"
        failure = None
        try:
            with log_path.open("w", encoding="utf-8") as log:
                log.write("command: " + repr(command) + "\n")
                log.flush()
                completed = subprocess.run(command, stdout=log, stderr=log, env=self._environment,
                                           timeout=self.timeout, shell=False, check=False)
            if completed.returncode != 0:
                failure = f"{stage} exit code {completed.returncode}"
        except (OSError, subprocess.TimeoutExpired) as error:
            failure = f"{type(error).__name__}: {error}"
        except KeyboardInterrupt:
            failure = "Docking interrupted"
            raise
        finally:
            if log_path.exists():
                self._logs.save(log_path, batch_id, stage, failed=failure is not None)
        if failure is not None:
            self.stats["backend_failures"] += 1
            tail = ""
            if log_path.exists():
                with log_path.open("rb") as log:
                    log.seek(max(0, log_path.stat().st_size - 8192))
                    tail = log.read().decode("utf-8", errors="replace")
            raise DockingError(f"{failure}\n{tail}")

    def _save_batch_logs(self, root, batch_id):
        for stage in ("backend", "ligandprep", "direct"):
            source = root/f"{stage}.log"
            if source.is_file():
                self._logs.save(source, batch_id, stage, failed=True)

    def _output_error(self, message, root, batch_id):
        self._save_batch_logs(root, batch_id)
        raise DockingError(message)

    def _run_backend(self, index_path, root, outputs, inner, batch_id, valid):
        cx, cy, cz = self.center
        sx, sy, sz = self.box_size
        if self.backend == "pipeline":
            command = [self.executable, "unidock_pipeline", "-r", str(self.protein_file), "-i", str(index_path),
                       "-sd", str(outputs), "-cx", str(cx), "-cy", str(cy), "-cz", str(cz),
                       "-sx", str(sx), "-sy", str(sy), "-sz", str(sz), "--seed", str(self.seed),
                       "-nm", str(self.num_modes), "--search_mode", self.search_mode, "-wd", str(inner)]
            self._run_command(command, root, batch_id, "backend")
            return set(valid)
        prepared = root/"prepared"
        prepared.mkdir()
        # Prepare ligands only. The receptor is passed unchanged to the engine.
        self._run_command([self.executable, "ligandprep", "-i", str(index_path),
                           "-sd", str(prepared), "-sf", "sdf"], root, batch_id, "ligandprep")
        ready = {i: prepared/f"{i}.sdf" for i in valid
                 if (prepared/f"{i}.sdf").is_file() and (prepared/f"{i}.sdf").stat().st_size}
        if not ready:
            self._output_error("Ligand preparation produced no numbered SDF files", root, batch_id)
        prepared_index = root/"prepared_index.txt"
        prepared_index.write_text("".join(str(ready[i])+"\n" for i in sorted(ready)), encoding="utf-8")
        command = self._direct_command(prepared_index, outputs)
        self._run_command(command, root, batch_id, "direct")
        return set(ready)

    def _direct_command(self, index_path, outputs):
        cx, cy, cz = self.center
        sx, sy, sz = self.box_size
        return [self.engine_executable, "--receptor", str(self.protein_file),
                   "--ligand_index", str(index_path), "--dir", str(outputs),
                   "--center_x", str(cx), "--center_y", str(cy), "--center_z", str(cz),
                   "--size_x", str(sx), "--size_y", str(sy), "--size_z", str(sz),
                   "--scoring", "vina", "--search_mode", self.search_mode,
                   "--num_modes", str(self.num_modes), "--energy_range", "3",
                   "--refine_step", "3", "--seed", str(self.seed), "--verbosity", "2", "--keep_nonpolar_H"]

    def redock_prepared(self, ligand, *, pose_output):
        """Reference-only redocking; reuse supplied PDBQT torsions/types/charges.

        Generated training ligands still use predict_details and ligandprep.
        This returns first-pose energy, never score-only of the input pose.
        """
        from molgen.scoring.inputs import first_pdbqt_score
        ligand = Path(ligand).resolve()
        if self.backend != "direct" or ligand.suffix.lower() != ".pdbqt" or not ligand.is_file():
            raise ValueError("Prepared reference docking requires direct backend and a PDBQT ligand")
        with tempfile.TemporaryDirectory(dir=self.work_dir) as temporary:
            root = Path(temporary)
            source = root/"reference.pdbqt"
            # Select only the first model, consistently with center/metadata reading.
            from molgen.scoring.inputs import first_pdbqt_pose
            source.write_text("".join(line for line in first_pdbqt_pose(ligand)
                                      if not line.startswith("MODEL")), encoding="utf-8")
            outputs = root/"outputs"
            outputs.mkdir()
            index = root/"index.txt"
            index.write_text(str(source)+"\n", encoding="utf-8")
            self._run_command(self._direct_command(index, outputs), root, "reference", "direct")
            files = list(outputs.glob("*.pdbqt"))
            if len(files) != 1:
                self._output_error("Expected one PDBQT output for the reference ligand", root, "reference")
            shutil.copyfile(files[0], pose_output)
            return first_pdbqt_score(files[0])

    def predict_details(self, smiles_list, *, batch_id=None):
        batch_id = batch_id or uuid.uuid4().hex
        if not isinstance(batch_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", batch_id):
            raise ValueError("batch_id 只能包含字母、数字、下划线或短横线")
        smiles_list = list(smiles_list)
        if not smiles_list:
            return []
        if not self.work_dir.is_dir():
            raise RuntimeError("对接引擎已关闭")
        self.stats["total_batches"] += 1
        self.stats["total_molecules"] += len(smiles_list)
        results = [DockingResult(None, "conformer_failed")] * len(smiles_list)
        with tempfile.TemporaryDirectory(dir=self.work_dir) as temporary:
            root = Path(temporary)
            inputs, outputs, inner = root / "inputs", root / "outputs", root / "work"
            for path in (inputs, outputs, inner):
                path.mkdir()
            with ThreadPoolExecutor(max_workers=self.n_workers) as executor:
                conformers = list(executor.map(self._conformer, ((i, s, inputs) for i, s in enumerate(smiles_list))))
            valid = {}
            for index, path, error in conformers:
                if path is None:
                    results[index] = DockingResult(None, "conformer_failed", error)
                else:
                    valid[index] = path
                    results[index] = DockingResult(None, "missing_output", "后端未输出此分子")
            self.stats["conf_failures"] += len(results) - len(valid)
            if not valid:
                return results
            index_path = root / "index.txt"
            index_path.write_text("".join(str(path) + "\n" for path in valid.values()), encoding="utf-8")
            ready = self._run_backend(index_path, root, outputs, inner, batch_id, valid)
            for index in set(valid)-ready:
                results[index] = DockingResult(None, "preparation_failed", "Ligand preparation produced no output")
            produced, missing_fields, readable_fields = set(), set(), set()
            for path in sorted(outputs.glob("*.sdf")):
                token = path.stem.split("_", 1)[0]
                if not token.isdigit() or int(token) not in ready:
                    self._output_error(f"无法映射后端输出文件: {path.name}", root, batch_id)
                index = int(token)
                if index in produced:
                    self._output_error(f"同一输入对应多个输出文件，无法确定第一姿态来源: {index}", root, batch_id)
                produced.add(index)
                try:
                    score = self._read_score(path)
                    readable_fields.add(index)
                    current = results[index]
                    if current.score is None or score < current.score:
                        results[index] = DockingResult(score, "success")
                except MissingScoreProperty as error:
                    missing_fields.add(index)
                    if results[index].score is None:
                        results[index] = DockingResult(None, "missing_score_property", f"{path.name}: {error}")
                except (ValueError, RuntimeError, OSError) as error:
                    if results[index].score is None:
                        results[index] = DockingResult(None, "invalid_output", f"{path.name}: {error}")
            if missing_fields and not readable_fields and missing_fields == produced:
                self._output_error(f"所有已输出配体缺少字段 {self.score_property!r}；请核对后端配置", root, batch_id)
            if not produced:
                self._output_error("后端返回成功但没有可映射的 SDF 输出", root, batch_id)
            if any(results[index].status != "success" for index in valid):
                self._save_batch_logs(root, batch_id)
            self.stats["dock_failures"] += sum(results[i].status != "success" for i in valid)
        return results


    def cleanup(self):
        self._temporary.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.cleanup()
