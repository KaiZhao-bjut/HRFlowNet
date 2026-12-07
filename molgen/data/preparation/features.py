"""1202-dimensional features, mmap output, streaming population normalization."""
import csv
from molgen.common.parallel import ordered_map
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, MACCSkeys
from molgen.common.io import write_json

FEATURE_NAMES = ["MolWt", "NumAtoms", "NumHeavyAtoms", "HBA", "HBD", "AromaticRings",
                 "AliphaticRings", "MolLogP", "TPSA", "RotatableBonds", "FractionCSP3"]
FP_DIM = 1024 + 167 + len(FEATURE_NAMES)


def molecule_features(row):
    mol = Chem.MolFromSmiles(row["SMILES"])
    if mol is None:
        raise ValueError(f"特征输入分子无效: {row['mol_id']}")
    values = np.empty(FP_DIM, dtype=np.float32)
    for fp, start, end in ((AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024, useChirality=False), 0, 1024),
                           (MACCSkeys.GenMACCSKeys(mol), 1024, 1191)):
        arr = np.zeros(end - start, dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(fp, arr)
        values[start:end] = arr
    values[1191:] = [Descriptors.MolWt(mol), mol.GetNumAtoms(), mol.GetNumHeavyAtoms(),
                     Descriptors.NumHAcceptors(mol), Descriptors.NumHDonors(mol),
                     Descriptors.NumAromaticRings(mol), Descriptors.NumAliphaticRings(mol),
                     Descriptors.MolLogP(mol), Descriptors.TPSA(mol),
                     Descriptors.NumRotatableBonds(mol), Descriptors.FractionCSP3(mol)]
    if not np.isfinite(values).all():
        raise ValueError(f"特征含 NaN/Inf: {row['mol_id']}")
    return row["mol_id"], row["SMILES"], values


def build_features(filtered, count, root, workers):
    matrix = np.lib.format.open_memmap(root / "features.npy", mode="w+", dtype="float32", shape=(count, FP_DIM))
    mean, m2 = np.zeros(11), np.zeros(11)
    # spawn is explicit: no worker depends on inherited process globals.
    with filtered.open(encoding="utf-8", newline="") as source, \
            (root / "index.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(["mol_id", "SMILES", "npy_row_idx"])
        n = 0
        for i, (mid, smi, values) in enumerate(ordered_map(molecule_features, csv.DictReader(source), workers)):
            matrix[i] = values
            writer.writerow([mid, smi, i])
            n = i + 1
            delta = values[1191:].astype(np.float64) - mean
            mean += delta / n
            m2 += delta * (values[1191:] - mean)
    if n != count:
        raise ValueError("分子数与特征行数不一致")
    scale = np.sqrt(np.maximum(m2 / count, 0))
    scale[scale < 1e-12] = 1
    for start in range(0, count, 8192):
        matrix[start:start + 8192, 1191:] = (matrix[start:start + 8192, 1191:] - mean) / scale
    matrix.flush()
    del matrix
    write_json(root / "scaler.json", {"mean": mean.tolist(), "scale": scale.tolist(),
               "feature_names": FEATURE_NAMES, "morgan_bits": 1024, "morgan_radius": 2, "morgan_use_chirality": False, "feature_version": 4,
               "maccs_bits": 167, "dimension": FP_DIM, "dtype": "float32"})
