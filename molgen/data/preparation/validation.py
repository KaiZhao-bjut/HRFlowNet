"""Strict artifact alignment checks before publishing a complete manifest."""
import csv
import json
import sqlite3
import tempfile
from pathlib import Path
import numpy as np
from molgen.data.preparation.templates import parse_templates




def _rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def validate_prepared(root):
    root = Path(root)
    features = np.load(root / "molecules/features.npy", mmap_mode="r", allow_pickle=False)
    clusters = np.load(root / "clusters/features.npy", mmap_mode="r", allow_pickle=False)
    scaler = json.loads((root / "molecules/scaler.json").read_text(encoding="utf-8"))
    if scaler.get("feature_version") != 4 or scaler.get("morgan_use_chirality") is not False:
        raise ValueError("必须重建 v4 数据：恢复原版不启用手性的 Morgan 特征")
    if len(scaler["feature_names"]) != 11 or len(scaler["mean"]) != 11 or len(scaler["scale"]) != 11:
        raise ValueError("理化性质标准化定义长度错误")
    if not np.isfinite(scaler["mean"]).all() or not np.isfinite(scaler["scale"]).all() or np.any(np.asarray(scaler["scale"]) <= 0):
        raise ValueError("标准化参数含非有限值或非正 scale")
    if features.ndim != 2 or not len(features) or features.shape[1] != scaler["dimension"]:
        raise ValueError("分子特征 shape 与定义不匹配")
    if clusters.ndim != 2 or not len(clusters) or clusters.shape[1] != features.shape[1]:
        raise ValueError("簇特征 shape 不匹配")
    for array in (features, clusters):
        if array.dtype != np.dtype("float32"):
            raise ValueError("特征必须为 float32")
        for start in range(0, len(array), 8192):
            if not np.isfinite(array[start:start + 8192]).all():
                raise ValueError("特征矩阵含 NaN/Inf")
    raw_roles = json.loads((root / "reactions/roles.json").read_text(encoding="utf-8"))
    roles = {int(k): v for k, v in raw_roles.items()}
    templates, expected_roles, expected_mask = parse_templates(root / "reactions/templates.txt")
    mask = np.load(root / "reactions/role_mask.npy", allow_pickle=False)
    if roles != expected_roles or mask.dtype != np.uint8 or not np.array_equal(mask, expected_mask):
        raise ValueError("角色/位置 mask 与模板重新解析结果不一致")
    with tempfile.TemporaryDirectory(prefix="validate-", dir=root) as temp:
        db = sqlite3.connect(str(Path(temp) / "checks.sqlite"))
        try:
            db.executescript("""
                CREATE TABLE molecules (id TEXT PRIMARY KEY, row_idx INTEGER UNIQUE NOT NULL);
                CREATE TABLE expected (role INTEGER, row_idx INTEGER, PRIMARY KEY(role,row_idx)) WITHOUT ROWID;
                CREATE TABLE actual (role INTEGER, row_idx INTEGER, cid INTEGER, PRIMARY KEY(role,row_idx)) WITHOUT ROWID;
            """)
            count = 0
            for row in _rows(root / "molecules/index.csv"):
                position = int(row["npy_row_idx"])
                if not row["mol_id"] or not row["SMILES"] or not 0 <= position < len(features):
                    raise ValueError(f"分子索引无效: {row}")
                db.execute("INSERT INTO molecules VALUES (?,?)", (row["mol_id"], position))
                count += 1
            if count != len(features):
                raise ValueError("分子索引与 NPY 行数不一致")
            for row in _rows(root / "reactions/assignments.csv"):
                rid, position = int(row["role_id"]), int(row["npy_row_idx"])
                if rid not in roles or not 0 <= position < count:
                    raise ValueError("角色分配包含未知角色或分子")
                db.execute("INSERT INTO expected VALUES (?,?)", (rid, position))
            cluster_map, expected_sizes = {}, {}
            for row in _rows(root / "clusters/index.csv"):
                rid, chunk, cid, size = (int(row[k]) for k in ("role_id", "chunk_id", "row_idx", "size"))
                if rid not in roles or chunk < 0 or size <= 0 or not 0 <= cid < len(clusters):
                    raise ValueError("簇元信息无效")
                if (rid, chunk) in cluster_map or cid in expected_sizes:
                    raise ValueError("重复的簇 ID 或角色/簇编号")
                cluster_map[rid, chunk] = cid
                expected_sizes[cid] = size
            if set(expected_sizes) != set(range(len(clusters))):
                raise ValueError("簇行号不连续或数量不一致")
            for row in _rows(root / "clusters/assignments.csv"):
                pair = int(row["role_id"]), int(row["chunk_id"])
                position = db.execute("SELECT row_idx FROM molecules WHERE id=?", (row["mol_id"],)).fetchone()
                if position is None or pair not in cluster_map:
                    raise ValueError(f"悬空簇成员: {row}")
                db.execute("INSERT INTO actual VALUES (?,?,?)", (pair[0], position[0], cluster_map[pair]))
            for left, right in (("expected", "actual"), ("actual", "expected")):
                if db.execute(f"SELECT role,row_idx FROM {left} EXCEPT SELECT role,row_idx FROM {right} LIMIT 1").fetchone():
                    raise ValueError("角色成员与簇成员集合不一致")
            if db.execute("SELECT row_idx FROM molecules EXCEPT SELECT row_idx FROM expected LIMIT 1").fetchone():
                raise ValueError("有 BB 没有角色/簇覆盖")
            sizes = dict(db.execute("SELECT cid,COUNT(*) FROM actual GROUP BY cid"))
            if sizes != expected_sizes:
                raise ValueError("簇声明大小与成员数不一致")
            return {"status": "passed", "molecules": count, "clusters": len(clusters),
                    "templates": len(templates), "role_memberships": sum(sizes.values())}
        except sqlite3.IntegrityError as error:
            raise ValueError("分子 ID/行号或同角色成员重复") from error
        finally:
            db.close()
