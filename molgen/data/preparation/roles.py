"""Persist role membership by explicit feature row index; match all roles."""
import csv
import sqlite3
from molgen.common.parallel import ordered_map
from rdkit import Chem

_patterns = None


def _init_worker(smarts):
    global _patterns
    _patterns = [Chem.MolFromSmarts(s) for s in smarts]
    if not _patterns or any(p is None for p in _patterns):
        raise ValueError("worker 缺少有效角色 SMARTS")


def _match(row):
    if _patterns is None:
        raise RuntimeError("角色 worker 未初始化")
    mol = Chem.MolFromSmiles(row["SMILES"])
    if mol is None:
        raise ValueError(f"角色输入分子无效: {row['mol_id']}")
    return int(row["npy_row_idx"]), [i for i, pattern in enumerate(_patterns) if mol.HasSubstructMatch(pattern)]


def assign_roles(index_path, roles, staging, output, workers):
    db_path = staging / "roles.sqlite"
    db = sqlite3.connect(db_path)
    try:
        db.execute("CREATE TABLE members (role INTEGER, row_idx INTEGER, PRIMARY KEY(role,row_idx)) WITHOUT ROWID")
        counts = [0] * len(roles)
        with index_path.open(encoding="utf-8", newline="") as stream, output.open("w", encoding="utf-8", newline="") as target:
            writer = csv.writer(target)
            writer.writerow(["npy_row_idx", "role_id"])
            for row_idx, matches in ordered_map(_match, csv.DictReader(stream), workers,
                                                  initializer=_init_worker,
                                                  initargs=([roles[i] for i in range(len(roles))],)):
                if not matches:
                    raise ValueError(f"已过滤分子失去角色匹配: feature row={row_idx}")
                db.executemany("INSERT INTO members VALUES (?,?)", [(rid, row_idx) for rid in matches])
                writer.writerows((row_idx, rid) for rid in matches)
                for rid in matches:
                    counts[rid] += 1
                if row_idx % 10000 == 0:
                    db.commit()
        db.commit()
        return db_path, counts
    finally:
        db.close()
