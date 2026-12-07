#!/usr/bin/env python3
"""Check a rigid PDBQT receptor and redock its reference ligand with UniDock.

By default, three docking seeds are used to assess recovery of the bound pose.
Use --static-only to check the inputs and box geometry. RDKit enables
symmetry-aware atom matching when SMILES metadata is available.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import traceback


VERSION = "1.0"
HYDROGEN_TYPES = {"H", "HD", "HS"}
ELEMENTS = {"A": "C", "C": "C", "N": "N", "NA": "N", "NS": "N",
            "O": "O", "OA": "O", "OS": "O", "S": "S", "SA": "S", "P": "P",
            "F": "F", "Cl": "Cl", "Br": "Br", "I": "I", "Si": "Si",
            "Mg": "Mg", "Mn": "Mn", "Zn": "Zn", "Ca": "Ca", "Fe": "Fe",
            "Cu": "Cu", "Ni": "Ni", "Co": "Co", "Cd": "Cd", "Hg": "Hg"}
AMINO_ACIDS = set("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL HID HIE HIP CYX CYM ASH GLH LYN".split())
LIMITATIONS = [
    "Pose recovery applies to the supplied PDBQT structures, torsions and docking settings.",
    "RMSD uses matched heavy atoms in the receptor frame and requires a known bound reference pose.",
]
SOURCES = [
    "https://github.com/dptech-corp/Uni-Dock/blob/main/unidock/README.md",
    "https://autodock-vina.readthedocs.io/en/latest/docking_basic.html",
    "https://www.rdkit.org/docs/source/rdkit.Chem.rdMolAlign.html",
]


class InputError(ValueError):
    pass


@dataclass(frozen=True)
class Atom:
    serial: int
    name: str
    residue: str
    chain: str
    resnum: str
    atom_type: str
    charge: float
    xyz: tuple

    @property
    def heavy(self):
        return self.atom_type not in HYDROGEN_TYPES and not re.fullmatch(r"G\d+", self.atom_type)

    @property
    def element(self):
        return "C" if re.fullmatch(r"CG\d+", self.atom_type) else ELEMENTS.get(self.atom_type)


@dataclass
class Pose:
    atoms: list = field(default_factory=list)
    text: str = ""
    smiles: str | None = None
    smiles_index: dict = field(default_factory=dict)
    score: float | None = None
    remarks: list = field(default_factory=list)
    branches: list = field(default_factory=list)
    torsdof: int | None = None
    source_sha256: str | None = None

    @property
    def heavy(self):
        return [atom for atom in self.atoms if atom.heavy]


def issue(report, code, message, severity="warning", *, blocks_pass=False):
    report["issues"].append(dict(code=code, message=message, severity=severity, blocks_pass=blocks_pass))


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    fd, name = tempfile.mkstemp(prefix="."+path.name+".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def model_blocks(text):
    """Split explicit models, preserving shared metadata; reject ambiguous mixes."""
    blocks, header, current = [], [], None
    for line in text.splitlines(keepends=True):
        if line.startswith("MODEL"):
            if current is not None:
                raise InputError("MODEL 嵌套或上一个 MODEL 缺少 ENDMDL")
            current = list(header)
        elif line.startswith("ENDMDL"):
            if current is None:
                raise InputError("孤立的 ENDMDL")
            blocks.append("".join(current))
            current = None
        elif current is not None:
            current.append(line)
        elif blocks:
            if line.strip() and not line.startswith(("END", "REMARK")):
                raise InputError("MODEL 以外出现结构记录")
        else:
            header.append(line)
    if current is not None:
        raise InputError("末尾 MODEL 缺少 ENDMDL")
    if not blocks:
        return [text]
    if any(line.startswith(("ATOM  ", "HETATM", "ROOT", "BRANCH")) for line in header):
        raise InputError("MODEL 之前出现另一组原子/扭转记录")
    return blocks


def parse_pose(text, *, ligand):
    pose = Pose(text=text)
    serials, root_atoms, containers, stack = set(), set(), [], []
    root_count = root_end = tors_count = 0
    in_root, root_finished = False, False
    scores, smiles_values = [], []
    for line_number, line in enumerate(text.splitlines(), 1):
        word = line.split(maxsplit=1)[0] if line.strip() else ""
        try:
            if ligand and tors_count and word in {"ATOM", "HETATM", "ROOT", "ENDROOT", "BRANCH", "ENDBRANCH", "TORSDOF"}:
                raise InputError("TORSDOF 后仍有结构/扭转记录")
            if word in {"ATOM", "HETATM"}:
                serial = int(line[6:11])
                xyz = tuple(float(line[start:start+8]) for start in (30, 38, 46))
                charge = float(line[70:76])
                atom_type = line[77:].strip()
                if serial <= 0 or serial in serials:
                    raise InputError("原子编号必须为正且不重复")
                if not line[12:16].strip() or not re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", atom_type):
                    raise InputError("缺少原子名称或 AutoDock 类型，或固定列不正确")
                if line[16:17] != " ":
                    raise InputError("存在未处理的 alternate location；请先选择一个构象")
                if not all(math.isfinite(v) for v in (*xyz, charge)):
                    raise InputError("坐标/电荷存在 NaN 或 Inf")
                if ligand:
                    if not in_root and not stack:
                        raise InputError("配体原子不在 ROOT 或 BRANCH 内")
                    if stack and not containers[-1] and serial != stack[-1][1]:
                        raise InputError("BRANCH 内首个原子必须为该 BRANCH 的 child")
                    (containers[-1] if stack else root_atoms).add(serial)
                serials.add(serial)
                pose.atoms.append(Atom(serial, line[12:16].strip(), line[17:20].strip(),
                                       line[21:22], line[22:26].strip(), atom_type, charge, xyz))
            elif word == "ROOT":
                root_count += 1
                if not ligand or root_count != 1 or stack or in_root or len(line.split()) != 1:
                    raise InputError("ROOT 无效；只支持单配体和刚性受体")
                in_root = True
            elif word == "ENDROOT":
                root_end += 1
                if not in_root or not root_atoms:
                    raise InputError("ENDROOT 无对应 ROOT 或 ROOT 为空")
                in_root, root_finished = False, True
            elif word == "BRANCH":
                if not ligand or not root_finished or in_root or len(line.split()) != 3:
                    raise InputError("BRANCH 位置或格式无效")
                parent, child = map(int, line.split()[1:])
                parent_atoms = containers[-1] if stack else root_atoms
                if parent not in parent_atoms or child in serials or child <= 0 or parent == child:
                    raise InputError("BRANCH 父原子不在当前片段，或 child 已出现/无效")
                pair = (parent, child)
                stack.append(pair)
                containers.append(set())
                pose.branches.append(pair)
            elif word == "ENDBRANCH":
                if len(line.split()) != 3 or not stack or tuple(map(int, line.split()[1:])) != stack[-1]:
                    raise InputError("BRANCH/ENDBRANCH 不匹配")
                if not containers[-1]:
                    raise InputError("空 BRANCH")
                stack.pop()
                containers.pop()
            elif word == "TORSDOF":
                if not ligand or stack or in_root or len(line.split()) != 2:
                    raise InputError("TORSDOF 位置或格式无效")
                tors_count += 1
                pose.torsdof = int(line.split()[1])
                if pose.torsdof < 0:
                    raise InputError("TORSDOF 为负数")
            elif word == "REMARK":
                pose.remarks.append(line)
                fields = line.split()
                if fields[:2] == ["REMARK", "SMILES"] and len(fields) == 3:
                    smiles_values.append(fields[2])
                elif fields[:3] == ["REMARK", "SMILES", "IDX"]:
                    numbers = list(map(int, fields[3:]))
                    if len(numbers) % 2:
                        raise InputError("SMILES IDX 不是成对索引")
                    for index, serial in zip(numbers[::2], numbers[1::2]):
                        if index <= 0 or serial <= 0 or index in pose.smiles_index:
                            raise InputError("SMILES IDX 非正或索引重复")
                        pose.smiles_index[index] = serial
                elif line.startswith("REMARK VINA RESULT:"):
                    score = float(line.split(":", 1)[1].split()[0])
                    if not math.isfinite(score):
                        raise InputError("对接分数非有限值")
                    scores.append(score)
            elif word in {"", "END", "TER"}:
                continue
            else:
                raise InputError(f"不支持的记录 {word}；不是本脚本支持的刚性受体/单配体 PDBQT")
        except (ValueError, IndexError) as error:
            raise InputError(f"第 {line_number} 行：{error}") from error
    if not pose.heavy:
        raise InputError("没有可用的物理重原子")
    if ligand and (root_count != 1 or root_end != 1 or not root_finished or in_root or stack or tors_count != 1):
        raise InputError("配体必须有完整 ROOT/BRANCH 树及唯一 TORSDOF")
    if len(smiles_values) > 1 or len(scores) > 1:
        raise InputError("单个姿态存在多条 SMILES 或 VINA RESULT")
    pose.smiles = smiles_values[0] if smiles_values else None
    pose.score = scores[0] if scores else None
    if pose.smiles_index and (len(set(pose.smiles_index.values())) != len(pose.smiles_index) or
                              any(serial not in serials for serial in pose.smiles_index.values())):
        raise InputError("SMILES IDX 的原子编号重复或不存在")
    return pose


def read_single(path, *, ligand):
    path = Path(path)
    if path.suffix.lower() != ".pdbqt" or not path.is_file():
        raise InputError(f"文件不存在或不是 PDBQT：{path}")
    data = path.read_bytes()
    text = data.decode("utf-8-sig")
    blocks = model_blocks(text)
    if len(blocks) != 1:
        raise InputError("输入有多个 MODEL，请先明确选出一个受体/参考配体姿态")
    pose = parse_pose(blocks[0], ligand=ligand)
    pose.source_sha256 = hashlib.sha256(data).hexdigest()
    return pose


def bounds(atoms):
    return [(min(atom.xyz[i] for atom in atoms), max(atom.xyz[i] for atom in atoms)) for i in range(3)]


def pose_summary(pose):
    heavy = pose.heavy
    total_charge = sum(a.charge for a in pose.atoms)
    if not math.isfinite(total_charge):
        raise InputError("部分电荷总和溢出，文件数值异常")
    return dict(atoms=len(pose.atoms), physical_heavy_atoms=len(heavy),
                atom_types=dict(Counter(atom.atom_type for atom in pose.atoms)),
                residues=dict(Counter(f"{a.residue}:{a.chain.strip()}:{a.resnum}" for a in pose.atoms)),
                bounds=bounds(heavy), total_partial_charge=total_charge,
                branches=len(pose.branches), torsdof=pose.torsdof, explicit_smiles=pose.smiles,
                smiles_mapping_atoms=len(pose.smiles_index), remarks=pose.remarks)


def make_box(reference, center=None, size=None, padding=5.):
    spans = bounds(reference.heavy)
    explicit_center = center is not None
    center = tuple(center) if center is not None else tuple((lo+hi)/2 for lo, hi in spans)
    if size is None:
        size = tuple(max(20., 2*max(abs(lo-c), abs(hi-c))+2*padding) for (lo, hi), c in zip(spans, center))
    size = tuple(size)
    margins = [(lo-(c-s/2), (c+s/2)-hi) for (lo, hi), c, s in zip(spans, center, size)]
    if (any(not math.isfinite(value) for value in (*center, *size, *(value for pair in margins for value in pair)))
            or any(value <= 0 for value in size)):
        raise InputError("盒子计算溢出或尺寸无效，请核查坐标数量级")
    return dict(center=center, size=size, reference_margin_per_side=margins,
                center_source="explicit" if explicit_center else "ligand_bounding_box")


class Neighbors:
    """Bounded-radius spatial hash; avoid a full ligand x receptor matrix."""
    def __init__(self, atoms, radius):
        self.radius = radius
        self.cells = defaultdict(list)
        for atom in atoms:
            self.cells[self.key(atom.xyz)].append(atom)

    def key(self, xyz):
        return tuple(math.floor(value/self.radius) for value in xyz)

    def around(self, xyz):
        key = self.key(xyz)
        for delta in itertools.product((-1, 0, 1), repeat=3):
            yield from self.cells.get(tuple(a+b for a, b in zip(key, delta)), ())


def distance(left, right):
    return math.dist(left, right)


def contacts(ligand, receptor_grid, cutoff, clash_distance):
    count, close_atoms, minimum, clashes = 0, 0, None, []
    residues = Counter()
    for atom in ligand.heavy:
        close = False
        for other in receptor_grid.around(atom.xyz):
            value = distance(atom.xyz, other.xyz)
            if value > cutoff:
                continue
            close = True
            count += 1
            minimum = value if minimum is None else min(value, minimum)
            residues[f"{other.residue}:{other.chain.strip()}:{other.resnum}"] += 1
            if value < clash_distance:
                if len(clashes) < 20:
                    clashes.append(dict(ligand_serial=atom.serial, receptor_serial=other.serial, distance=value))
        close_atoms += int(close)
    return dict(contact_cutoff=cutoff, atom_pairs_within_cutoff=count, ligand_atoms_with_contacts=close_atoms,
                minimum_distance_within_cutoff=minimum, severe_clash_pairs_first_20=clashes,
                contacting_residues=dict(residues))


def input_checks(reference, receptor, box, report, args):
    for role, pose in (("ligand", reference), ("receptor", receptor)):
        unknown = sorted({a.atom_type for a in pose.heavy if a.element is None})
        if unknown:
            issue(report, "unknown_atom_type", f"{role} 存在需确认安装版本支持的原子类型：{unknown}", blocks_pass=True)
        if all(abs(atom.charge) < 1e-8 for atom in pose.atoms):
            issue(report, "all_zero_charges", f"{role} 的所有部分电荷均为零，请确认制备方法", blocks_pass=True)
        if any(abs(atom.charge) > 3.5 for atom in pose.atoms):
            issue(report, "large_atomic_charge", f"{role} 存在绝对值大于 3.5 的原子部分电荷", blocks_pass=True)
    if any(min(margins) < -1e-6 for margins in box["reference_margin_per_side"]):
        issue(report, "reference_outside_box", "参考配体未完整处于搜索盒内", "error")
    elif min(min(margins) for margins in box["reference_margin_per_side"]) < 2:
        issue(report, "small_box_margin", "盒子某侧距当前参考配体不足 2 Å，搜索余量较小", blocks_pass=True)
    grid = Neighbors(receptor.heavy, max(args.contact_distance, args.clash_distance))
    geometry = contacts(reference, grid, args.contact_distance, args.clash_distance)
    report["reference_geometry"] = geometry
    if geometry["severe_clash_pairs_first_20"]:
        issue(report, "reference_severe_clash", f"参考配体与受体存在小于 {args.clash_distance} Å 的重原子重叠；排查未移除的同一配体/坐标/共价体系", "error")
    if not geometry["atom_pairs_within_cutoff"]:
        issue(report, "no_reference_contacts", "参考配体附近未找到受体重原子，不能确认它位于该受体结合位点", blocks_pass=True)
    same_residues = {(a.chain, a.resnum, a.residue) for a in reference.heavy} & {(a.chain, a.resnum, a.residue) for a in receptor.heavy}
    if same_residues:
        issue(report, "shared_residue_identifiers", f"受体/配体有相同残基标识，核查受体是否残留配体：{sorted(same_residues)}", blocks_pass=True)
    coordinates = [tuple(a.xyz) for a in reference.heavy]
    if len(coordinates) != len(set(coordinates)):
        issue(report, "duplicate_ligand_coordinates", "不同配体重原子具有完全相同坐标", "error")
    serials = {atom.serial: atom for atom in reference.atoms}
    branch_lengths = [dict(parent=parent, child=child,
                           distance=distance(serials[parent].xyz, serials[child].xyz)) for parent, child in reference.branches]
    report["reference_branch_bonds"] = branch_lengths
    if any(item["distance"] < .5 or item["distance"] > 3 for item in branch_lengths):
        issue(report, "invalid_branch_geometry", "BRANCH 声明的键长小于 0.5 Å 或大于 3 Å，请核查扭转树和坐标", "error")
    if reference.torsdof != len(reference.branches):
        issue(report, "torsdof_branch_difference", "TORSDOF 与 BRANCH 数不同；环约束/特殊扭转可能允许此情况，已记录而不直接拒绝", "info")
    hetero = Counter(a.residue for a in receptor.atoms if a.residue not in AMINO_ACIDS)
    report["retained_nonstandard_residues"] = dict(hetero)
    notes = [line for line in receptor.remarks + reference.remarks if re.search(r"truncat|missing|capped|repair", line, re.I)]
    if notes:
        issue(report, "preparation_annotations", "输入备注包含截断/补建/缺失处理；自动检查不能验证这些制备选择的生物化学正确性", "info")
        report["preparation_annotations"] = notes
    return grid


def atom_correspondence(reference, pose):
    """Match heavy atoms by unique atom identifiers."""
    if len(reference.heavy) != len(pose.heavy):
        raise InputError("输出与参考配体重原子数不同")
    for label, key in (("serial_name_type", lambda a: (a.serial, a.name, a.atom_type)),
                       ("unique_name_type", lambda a: (a.name, a.atom_type))):
        ref = {key(atom): atom for atom in reference.heavy}
        out = {key(atom): atom for atom in pose.heavy}
        if len(ref) == len(reference.heavy) and len(out) == len(pose.heavy) and ref.keys() == out.keys():
            return [(atom, out[key(atom)]) for atom in reference.heavy], label
    raise InputError("输出原子身份无法与参考可靠匹配；不使用原子行号或空间最近邻凑配对")


def rmsd(pairs):
    return coordinate_rmsd((a.xyz, b.xyz) for a, b in pairs)


def coordinate_rmsd(pairs):
    distances = [distance(left, right) for left, right in pairs]
    if not distances or any(not math.isfinite(value) for value in distances):
        raise InputError("RMSD 对应为空或坐标差溢出")
    largest = max(distances)
    return largest*math.sqrt(sum((value/largest)**2 for value in distances)/len(distances)) if largest else 0.


class ChemicalReference:
    """Optional stereo-preserving graph automorphisms, without coordinate fit."""
    def __init__(self, reference, report, max_matches):
        self.permutations, self.atom_order, self.complete = [], [], False
        self.available = False
        chemistry = report["chemistry"] = dict(status="not_available", symmetry_corrected=False)
        if not reference.smiles:
            chemistry["reason"] = "无显式 REMARK SMILES；不从 PDBQT 坐标猜测键级"
            return
        try:
            from rdkit import Chem, __version__ as rdkit_version
        except ImportError:
            chemistry["reason"] = "未找到 RDKit，继续做原子身份 RMSD；脚本不会安装环境"
            return
        try:
            molecule = Chem.MolFromSmiles(reference.smiles)
            if molecule is None:
                raise InputError("REMARK SMILES 无法解析")
            if len(Chem.GetMolFrags(molecule)) != 1:
                raise InputError("参考 SMILES 含多个独立片段，不属于单配体验证范围")
            if any(a.GetAtomicNum() == 1 for a in molecule.GetAtoms()) or molecule.GetNumAtoms() != len(reference.heavy):
                raise InputError("SMILES 重原子数与 PDBQT 不一致或包含未处理显式氢")
            expected = Counter(a.GetSymbol() for a in molecule.GetAtoms())
            found = Counter(a.element for a in reference.heavy)
            if expected != found:
                raise InputError("SMILES 与 PDBQT 重原子元素组成不一致")
            formal_charge = sum(a.GetFormalCharge() for a in molecule.GetAtoms())
            partial_charge = sum(a.charge for a in reference.atoms)
            chemistry.update(formal_charge=formal_charge, total_partial_charge=partial_charge,
                             rdkit_version=rdkit_version)
            if abs(formal_charge-partial_charge) > .25:
                issue(report, "ligand_charge_mismatch", "配体 SMILES 形式电荷与 PDBQT 部分电荷总和相差超过 0.25", blocks_pass=True)
            if set(reference.smiles_index) != set(range(1, molecule.GetNumAtoms()+1)):
                chemistry.update(status="identity_rmsd_only", reason="缺少完整 SMILES IDX，不能可靠建立图对称映射")
                return
            serials = {a.serial: a for a in reference.heavy}
            self.atom_order = [serials[reference.smiles_index[i+1]] for i in range(molecule.GetNumAtoms())]
            for index, atom in enumerate(self.atom_order):
                if atom.element != molecule.GetAtomWithIdx(index).GetSymbol():
                    raise InputError("SMILES IDX 元素映射不一致")
            matches = molecule.GetSubstructMatches(molecule, uniquify=False, useChirality=True, maxMatches=max_matches+1)
            self.complete = len(matches) <= max_matches
            self.permutations = list(matches[:max_matches])
            if not self.permutations:
                raise InputError("无法构建保留立体化学的自同构映射")
            self.available = True
            chemistry.update(status="checked_metadata", symmetry_corrected=True,
                symmetry_mappings=len(self.permutations), symmetry_enumeration_complete=self.complete,
                symmetry_policy="same graph, bond orders/formal charges and chirality; no resonance relabeling or coordinate fitting")
        except (RuntimeError, ValueError, KeyError) as error:
            chemistry.update(status="metadata_problem", reason=str(error))
            issue(report, "chemical_metadata", f"配体化学元数据需要确认：{error}", blocks_pass=True)

    def evaluate(self, pairs):
        if not self.available:
            return None
        output = {a.serial: b for a, b in pairs}
        minimum = math.inf
        for match in self.permutations:
            # Probe i maps to reference match[i]. Identity pairing is preserved
            # separately; this accepts only actual graph automorphisms.
            value = coordinate_rmsd((output[atom.serial].xyz, self.atom_order[match[i]].xyz)
                                    for i, atom in enumerate(self.atom_order))
            minimum = min(minimum, value)
        return minimum


def gpu_environment(device):
    match = re.fullmatch(r"cuda:(\d+)", device)
    if not match:
        raise ValueError("--device 必须为 cuda:0、cuda:1 等逻辑编号")
    index = int(match.group(1))
    environment = os.environ.copy()
    visible = environment.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        devices = [value.strip() for value in visible.split(",") if value.strip()]
        if "-1" in devices or len(devices) != len(set(devices)):
            raise ValueError("CUDA_VISIBLE_DEVICES 禁用了 GPU 或含重复设备，请明确设置可见设备")
        if index >= len(devices):
            raise ValueError("--device 超出 CUDA_VISIBLE_DEVICES 可见列表")
        selected = devices[index]
    else:
        selected = str(index)
    environment["CUDA_VISIBLE_DEVICES"] = selected
    return environment


def command_for(binary, receptor, index, directory, box, seed, args):
    cx, cy, cz = box["center"]
    sx, sy, sz = box["size"]
    return [binary, "--receptor", str(receptor), "--ligand_index", str(index), "--dir", str(directory),
            "--center_x", str(cx), "--center_y", str(cy), "--center_z", str(cz),
            "--size_x", str(sx), "--size_y", str(sy), "--size_z", str(sz),
            "--scoring", "vina", "--search_mode", args.search_mode, "--num_modes", str(args.num_modes),
            "--energy_range", "3", "--refine_step", "3", "--seed", str(seed), "--verbosity", "2", "--keep_nonpolar_H"]


def evaluate_output(path, reference, chemical, grid, args):
    rows = []
    for rank, text in enumerate(model_blocks(Path(path).read_text(encoding="utf-8-sig")), 1):
        pose = parse_pose(text, ligand=True)
        if pose.score is None:
            raise InputError("输出姿态缺少有限的 REMARK VINA RESULT 分数")
        mapping_error = None
        try:
            pairs, matching = atom_correspondence(reference, pose)
            identity = rmsd(pairs)
            symmetry = chemical.evaluate(pairs)
            effective = symmetry if symmetry is not None else identity
        except InputError as error:
            matching, identity, symmetry, effective = "unavailable", None, None, None
            mapping_error = str(error)
        geometry = contacts(pose, grid, args.contact_distance, args.clash_distance)
        in_box = all(abs(atom.xyz[i]-args.box["center"][i]) <= args.box["size"][i]/2 + .1
                     for atom in pose.heavy for i in range(3))
        rows.append(dict(pose_rank=rank, docking=pose.score, rmsd_identity=identity,
                         rmsd_symmetry=symmetry, rmsd_used=effective, atom_matching=matching,
                         rmsd_within_threshold=effective is not None and effective <= args.rmsd_threshold,
                         mapping_error=mapping_error,
                         in_box=in_box, severe_clash=bool(geometry["severe_clash_pairs_first_20"]),
                         receptor_contacts=geometry["atom_pairs_within_cutoff"],
                         pose_recovered=effective is not None and effective <= args.rmsd_threshold and in_box and
                                        not geometry["severe_clash_pairs_first_20"] and geometry["atom_pairs_within_cutoff"] > 0))
    if not rows:
        raise InputError("输出不包含姿态")
    return rows


def redock(reference, receptor, chemical, grid, report, args):
    binary = shutil.which(args.unidock)
    if binary is None:
        raise RuntimeError("找不到 UniDock 可执行文件；请在已有 UniDock 环境执行")
    environment = gpu_environment(args.device)
    report["backend"] = dict(executable=binary, executable_sha256=sha256(binary),
        cuda_visible_devices=environment["CUDA_VISIBLE_DEVICES"], scoring="vina", search_mode=args.search_mode,
        refine_step=3, energy_range=3, keep_nonpolar_H=True, num_modes=args.num_modes)
    inputs = args.output/"inputs"
    inputs.mkdir()
    # Snapshot inputs, removing only a single MODEL wrapper already validated.
    receptor_path, ligand_path = inputs/"receptor.pdbqt", inputs/"reference.pdbqt"
    receptor_path.write_text(receptor.text.rstrip()+"\n", encoding="utf-8")
    ligand_path.write_text(reference.text.rstrip()+"\n", encoding="utf-8")
    report["backend"]["input_snapshot"] = "atom/torsion records unchanged; single MODEL wrapper omitted"
    for seed in args.seeds:
        directory = args.output/f"seed-{seed}"
        directory.mkdir()
        poses_dir = directory/"poses"
        poses_dir.mkdir()
        index = directory/"ligands.txt"
        # Relative index entries keep whitespace in the parent output path out
        # of UniDock's whitespace-separated ligand-index parser.
        index.write_text("../inputs/reference.pdbqt\n", encoding="utf-8")
        command = command_for(binary, receptor_path, index, poses_dir, args.box, seed, args)
        write_json(directory/"command.json", dict(argv=command, cuda_visible_devices=environment["CUDA_VISIBLE_DEVICES"]))
        run = dict(seed=seed, state="running", poses=[], started_utc=now())
        report["redocking"].append(run)
        write_json(args.output/"report.json", report)
        print(f"Redocking seed {seed}. Log: {directory/'unidock.log'}", flush=True)
        try:
            with (directory/"unidock.log").open("w", encoding="utf-8") as log:
                result = subprocess.run(command, cwd=directory, env=environment, stdout=log,
                                        stderr=subprocess.STDOUT, timeout=args.timeout, check=False)
            run["returncode"] = result.returncode
            if result.returncode != 0:
                raise RuntimeError(f"UniDock 退出码 {result.returncode}；见该 seed 的 unidock.log")
            produced = list(poses_dir.glob("*.pdbqt"))
            if len(produced) != 1:
                raise InputError(f"应有且仅有一份配体输出，实际为 {len(produced)}")
            rows = evaluate_output(produced[0], reference, chemical, grid, args)
            run.update(state="completed", poses=rows, output=str(produced[0]),
                       top1_rmsd=rows[0]["rmsd_used"], top1_docking=rows[0]["docking"],
                       top1_recovered=rows[0]["pose_recovered"],
                       best_pose_rmsd=min((row["rmsd_used"] for row in rows if row["rmsd_used"] is not None), default=None),
                       any_pose_recovered=any(row["pose_recovered"] for row in rows))
            if any(row["mapping_error"] for row in rows):
                issue(report, "output_atom_mapping", f"seed={seed} 有输出姿态无法可靠映射参考原子，不能据此认定 RMSD 通过", blocks_pass=True)
            if any(rows[i]["docking"] > rows[i+1]["docking"]+.001 for i in range(len(rows)-1)):
                issue(report, "output_energy_order", f"seed={seed} 输出分数未按由低到高排列，不能确认首姿态为后端 Top1", blocks_pass=True)
            if rows[0]["docking"] >= 0:
                issue(report, "nonnegative_top1", f"seed={seed} 首姿态为非负分，当前训练默认 docking 奖励不接受", blocks_pass=True)
            rmsd_text = f"{rows[0]['rmsd_used']:.3f} Å" if rows[0]["rmsd_used"] is not None else "unavailable"
            print(f"Seed {seed}: docking score {rows[0]['docking']:.3f}, top-ranked pose RMSD {rmsd_text}", flush=True)
        except KeyboardInterrupt:
            run.update(state="interrupted", error="验证被中断；本次 seed 未完成")
            raise
        except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as error:
            run.update(state="failed", error=f"{type(error).__name__}: {error}")
            issue(report, "redocking_failed", f"seed={seed}：{error}", "error")
        finally:
            run["finished_utc"] = now()
            write_json(args.output/"report.json", report)


def conclude(report, args):
    runs = report["redocking"]
    completed = [run for run in runs if run["state"] == "completed"]
    recovered = sum(run.get("top1_recovered", False) for run in completed)
    required = math.ceil(len(args.seeds)*args.min_pass_rate-1e-12)
    input_errors = [item for item in report["issues"] if item["severity"] == "error" and item["code"] not in {"redocking_failed", "execution_error"}]
    errors = any(item["severity"] == "error" for item in report["issues"])
    review = any(item["blocks_pass"] for item in report["issues"])
    usable = False if input_errors else True if completed else None
    report["file_usable_for_unidock"] = usable
    report["pose_validation"] = dict(
        state="not_run" if args.static_only else "passed" if recovered >= required else "not_passed",
        reference_is_bound_asserted=args.reference_is_bound,
        rmsd_threshold=args.rmsd_threshold, rmsd_definition="physical heavy atoms in receptor frame; no fitting",
        requested_runs=len(args.seeds), completed_runs=len(completed),
        required_top1_successes=required, top1_successes=recovered,
        any_pose_successes=sum(run.get("any_pose_recovered", False) for run in completed))
    if not args.reference_is_bound and not args.static_only:
        report["pose_validation"]["state"] = "reference_not_confirmed"
    if errors:
        verdict, meaning = "FAIL", "Check the reported input or execution errors."
    elif args.static_only:
        verdict, meaning = "REVIEW", "Static checks completed. Run redocking to assess pose recovery."
    elif not args.reference_is_bound:
        verdict, meaning = "REVIEW", "Confirm that the reference is a known bound pose in this receptor's coordinate frame."
    elif recovered < required:
        verdict, meaning = "REVIEW", "Too few runs recovered the reference as the top-ranked pose."
    elif review:
        verdict, meaning = "REVIEW", "Pose recovery met the threshold. Review the flagged inputs or atom mappings."
    else:
        verdict, meaning = "PASS", "The top-ranked poses met the configured recovery criterion."
    report.update(verdict=verdict, conclusion=meaning,
                  state="interrupted" if report.get("interrupted") else "completed", finished_utc=now())
    return {"PASS": 0, "REVIEW": 2, "FAIL": 1}[verdict]


def publish(report, args):
    import csv
    rows = [dict(seed=run["seed"], **pose) for run in report["redocking"] for pose in run["poses"]]
    fields = ["seed", "pose_rank", "docking", "rmsd_identity", "rmsd_symmetry", "rmsd_used", "atom_matching",
              "rmsd_within_threshold", "in_box", "severe_clash", "receptor_contacts", "pose_recovered", "mapping_error"]
    with (args.output/"poses.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    write_json(args.output/"report.json", report)
    usable = {True: "confirmed by docking", False: "failed input checks", None: "unconfirmed"}[report["file_usable_for_unidock"]]
    validation = report["pose_validation"]
    recovery = ("Pose recovery: skipped (--static-only)" if args.static_only else
                f"Top-ranked pose recovery: {validation['top1_successes']}/{validation['requested_runs']} runs (minimum {validation['required_top1_successes']})")
    lines = [f"{report['verdict']} — {report['conclusion']}", f"UniDock input: {usable}", recovery,
             f"RMSD threshold: {validation['rmsd_threshold']} Å",
             f"Bound reference pose: {'confirmed by user' if args.reference_is_bound else 'unconfirmed'}"]
    if "box" in report:
        lines.append(f"Docking box: center={report['box']['center']}, size={report['box']['size']} Å")
    lines += [f"[{item['severity']}] {item['code']}: {item['message']}" for item in report["issues"]]
    lines += ["", "Method"] + LIMITATIONS
    text = "\n".join(lines)+"\n"
    (args.output/"summary.txt").write_text(text, encoding="utf-8")
    print(text, flush=True)
    print(f"Full report: {args.output/'report.json'}", flush=True)


def parser():
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--receptor", required=True, type=Path)
    command.add_argument("--ligand", required=True, type=Path, help="Reference PDBQT with its bound coordinates")
    command.add_argument("--output", required=True, type=Path, help="New directory for validation results")
    command.add_argument("--center", nargs=3, type=float)
    command.add_argument("--box-size", nargs=3, type=float, help="Default native bounding box + padding, each axis at least 20 A")
    command.add_argument("--padding", type=float, default=5.)
    command.add_argument("--reference-is-bound", action="store_true", help="Use the supplied ligand as a known bound pose in this receptor frame")
    command.add_argument("--static-only", action="store_true", help="Check the input structures and box geometry only")
    command.add_argument("--device", default="cuda:0", help="Logical index within inherited CUDA_VISIBLE_DEVICES")
    command.add_argument("--unidock", default="unidock")
    command.add_argument("--search-mode", choices=["fast", "balance", "detail"], default="balance")
    command.add_argument("--num-modes", type=int, default=5)
    command.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    command.add_argument("--timeout", type=float, default=600., help="Seconds per seed")
    command.add_argument("--rmsd-threshold", type=float, default=2.)
    command.add_argument("--min-pass-rate", type=float, default=2/3)
    command.add_argument("--contact-distance", type=float, default=4.)
    command.add_argument("--clash-distance", type=float, default=1.)
    command.add_argument("--max-symmetry-matches", type=int, default=10000)
    return command


def main(argv=None):
    command = parser()
    args = command.parse_args(argv)
    for key in ("padding", "timeout", "rmsd_threshold", "contact_distance", "clash_distance"):
        if not math.isfinite(getattr(args, key)) or getattr(args, key) <= 0:
            command.error(f"{key} must be finite and positive")
    if not math.isfinite(args.min_pass_rate) or not 0 < args.min_pass_rate <= 1:
        command.error("min-pass-rate must be in (0,1]")
    if args.num_modes < 1 or args.max_symmetry_matches < 1:
        command.error("num-modes/max-symmetry-matches must be positive")
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 or seed >= 2**31 for seed in args.seeds):
        command.error("Seeds must be unique integers in [0, 2**31)")
    if args.clash_distance > args.contact_distance:
        command.error("clash-distance must not exceed contact-distance")
    for key in ("center", "box_size"):
        vector = getattr(args, key)
        if vector is not None and any(not math.isfinite(v) or (key == "box_size" and v <= 0) for v in vector):
            command.error(f"Invalid {key}")
    args.output = args.output.expanduser().resolve()
    args.receptor = args.receptor.expanduser().resolve()
    args.ligand = args.ligand.expanduser().resolve()
    if args.output.exists():
        command.error("Output directory exists; choose a fresh output directory")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(schema_version=1, tool_version=VERSION, started_utc=now(), state="running", issues=[], redocking=[],
        request={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        limitations=LIMITATIONS, sources=SOURCES, file_usable_for_unidock=None,
        script_sha256=sha256(__file__), python_version=sys.version,
        measurement="prepared_pdbqt_global_redocking", same_ligand_preparation_as_training=False,
        training_preparation_validation="not_performed")
    write_json(args.output/"report.json", report)
    def stop(signum, frame):
        raise KeyboardInterrupt(f"Signal {signum}")
    previous = signal.signal(signal.SIGTERM, stop)
    try:
        reference = read_single(args.ligand, ligand=True)
        receptor = read_single(args.receptor, ligand=False)
        report["inputs"] = {"ligand": dict(path=str(args.ligand), sha256=reference.source_sha256, **pose_summary(reference)),
                            "receptor": dict(path=str(args.receptor), sha256=receptor.source_sha256, **pose_summary(receptor))}
        box = make_box(reference, args.center, args.box_size, args.padding)
        args.box = report["box"] = box
        grid = input_checks(reference, receptor, box, report, args)
        report["chemistry"] = {"status": "not_run_static_only"}
        if not args.static_only and not any(item["severity"] == "error" for item in report["issues"]):
            chemical = ChemicalReference(reference, report, args.max_symmetry_matches)
            redock(reference, receptor, chemical, grid, report, args)
            if any(sha256(path) != report["inputs"][key]["sha256"] for key, path in (("ligand", args.ligand), ("receptor", args.receptor))):
                issue(report, "input_changed", "验证期间输入文件改变；本次结果不可用于确认原始文件", "error")
    except InputError as error:
        issue(report, "input_error", str(error), "error")
    except KeyboardInterrupt as error:
        issue(report, "execution_error", f"验证已中断：{error}", "error")
        report["interrupted"] = True
    except Exception as error:
        issue(report, "execution_error", f"{type(error).__name__}: {error}", "error")
        (args.output/"exception.log").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        signal.signal(signal.SIGTERM, previous)
    result = conclude(report, args)
    publish(report, args)
    return 130 if report.get("interrupted") else result


if __name__ == "__main__":
    raise SystemExit(main())
