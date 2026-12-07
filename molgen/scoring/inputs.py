"""Coordinate reading is separate from chemical structure reconstruction."""
import math
from pathlib import Path


def first_pdbqt_pose(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("ENDMDL"):
                break
            yield line


def reference_center(path):
    path = Path(path)
    if path.suffix.lower() == ".mol2":
        from rdkit import Chem
        # Preserve the original reader, hydrogen handling and numpy mean exactly.
        molecule = Chem.MolFromMol2File(str(path))
        if molecule is None or not molecule.GetNumConformers() or not molecule.GetNumAtoms():
            raise ValueError("参考 MOL2 缺少有效坐标")
        return molecule.GetConformer().GetPositions().mean(axis=0)
    if path.suffix.lower() != ".pdbqt":
        raise ValueError("Reference ligand must be MOL2 or PDBQT")
    coordinates = []
    for line in first_pdbqt_pose(path):
        if line.startswith(("ATOM  ", "HETATM")):
            atom_type = line[77:].strip()
            if not atom_type:
                raise ValueError("PDBQT atom lacks an AutoDock type")
            if atom_type in {"H", "HD", "HS"}:
                continue
            if atom_type.startswith("G"):
                # Meeko ring-closure glue atoms are not physical atoms.
                continue
            point = tuple(float(line[i:i+8]) for i in (30, 38, 46))
            if not all(math.isfinite(v) for v in point):
                raise ValueError("PDBQT coordinates contain NaN/Inf")
            coordinates.append(point)
    if not coordinates:
        raise ValueError("PDBQT first pose has no heavy-atom coordinates")
    return tuple(sum(p[i] for p in coordinates)/len(coordinates) for i in range(3))


def pdbqt_smiles(path):
    # Read only explicit molecular SMILES metadata; never infer bond orders from coordinates.
    values = []
    for line in first_pdbqt_pose(path):
        fields = line.split()
        if len(fields) == 3 and fields[:2] == ["REMARK", "SMILES"]:
            values.append(fields[2])
    if len(values) > 1:
        raise ValueError("Multiple REMARK SMILES entries: supply one ligand, not a multi-ligand/flexible-receptor file")
    return values[0] if values else None


def first_pdbqt_score(path):
    for line in first_pdbqt_pose(path):
        if line.startswith("REMARK VINA RESULT:"):
            value = float(line.split()[3])
            if not math.isfinite(value):
                raise ValueError("PDBQT score contains NaN/Inf")
            return value
    raise ValueError("First PDBQT pose lacks REMARK VINA RESULT; check the installed Uni-Dock version")
