"""Build mmap-friendly cluster rows without copying SMILES per membership."""
import csv
import numpy as np
from molgen.data.index import read_index
from molgen.data.validation import validate_index


def _rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def build_indices(root):
    lookup = {r["mol_id"]: int(r["npy_row_idx"]) for r in _rows(root / "molecules/index.csv")}
    clusters = sorted(_rows(root / "clusters/index.csv"), key=lambda r: int(r["row_idx"]))
    if [int(r["row_idx"]) for r in clusters] != list(range(len(clusters))):
        raise ValueError("Cluster IDs must be contiguous")
    mapping = {(int(r["role_id"]), int(r["chunk_id"])): i for i, r in enumerate(clusters)}
    sizes = np.array([int(r["size"]) for r in clusters], dtype=np.int64)
    offsets = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(sizes)))
    np.save(root / "indices/cluster_offsets.npy", offsets, allow_pickle=False)
    members = np.lib.format.open_memmap(root / "indices/cluster_rows.npy", mode="w+",
                                       dtype="int64", shape=(int(offsets[-1]),))
    positions = offsets[:-1].copy()
    for row in _rows(root / "clusters/assignments.csv"):
        cid = mapping[int(row["role_id"]), int(row["chunk_id"])]
        if positions[cid] >= offsets[cid+1]:
            raise ValueError("Cluster assignment count exceeds declared size")
        members[positions[cid]] = lookup[row["mol_id"]]
        positions[cid] += 1
    if not np.array_equal(positions, offsets[1:]):
        raise ValueError("Cluster assignment count does not match declared size")
    members.flush()
    del members, lookup
    index = read_index(root)
    features = np.load(root / "molecules/features.npy", mmap_mode="r", allow_pickle=False)
    cluster_features = np.load(root / "clusters/features.npy", mmap_mode="r", allow_pickle=False)
    mask = np.load(root / "reactions/role_mask.npy", allow_pickle=False)
    validate_index(index, features, cluster_features, index["roles"], index["template_smarts"], mask)
    return {"molecules": len(index["mol_lookup"]), "roles": index["n_roles"], "templates": index["n_templates"],
            "clusters": index["n_clusters"], "feature_dimension": index["fp_dim"],
            "bi_actions": index["n_bi_reactions"], "unary_actions": len(index["uni_template_indices"]),
            "max_cluster_size": index["max_cluster_size"]}
