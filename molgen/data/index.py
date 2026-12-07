"""Read-only numeric cluster membership; molecule strings have one runtime source."""
import csv
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
import numpy as np

R1, R2, UNARY = 1, 2, 4


def _rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


class MemberSequence(Sequence):
    def __init__(self, rows, smiles):
        self.rows, self.smiles = rows, smiles

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, position):
        if isinstance(position, slice):
            return MemberSequence(self.rows[position], self.smiles)
        row = int(self.rows[position])
        return self.smiles[row], row


class ClusterMembers(Mapping):
    def __init__(self, offsets, rows, smiles, clusters):
        if (offsets.dtype != np.int64 or rows.dtype != np.int64 or
                offsets.shape != (clusters+1,) or rows.ndim != 1 or
                offsets[0] != 0 or offsets[-1] != len(rows) or np.any(np.diff(offsets) <= 0)):
            raise ValueError("Invalid compact cluster offsets")
        for start in range(0, len(rows), 65536):
            part = rows[start:start+65536]
            if np.any(part < 0) or np.any(part >= len(smiles)):
                raise ValueError("Cluster member row is out of bounds")
        self.offsets, self.rows, self.smiles = offsets, rows, smiles

    def __len__(self):
        return len(self.offsets)-1

    def __iter__(self):
        return iter(range(len(self)))

    def __getitem__(self, cluster):
        if not 0 <= cluster < len(self):
            raise KeyError(cluster)
        return MemberSequence(self.rows[self.offsets[cluster]:self.offsets[cluster+1]], self.smiles)


def read_index(root):
    lookup = {r["mol_id"]: (r["SMILES"], int(r["npy_row_idx"])) for r in _rows(root / "molecules/index.csv")}
    roles = {int(k): v for k, v in json.loads((root / "reactions/roles.json").read_text(encoding="utf-8")).items()}
    templates = (root / "reactions/templates.txt").read_text(encoding="utf-8").splitlines()
    mask = np.load(root / "reactions/role_mask.npy", allow_pickle=False)
    role_chunk, cluster_role = {}, {}
    role_clusters = defaultdict(list)
    for row in _rows(root / "clusters/index.csv"):
        cid, rid, chunk = (int(row[k]) for k in ("row_idx", "role_id", "chunk_id"))
        role_chunk[rid, chunk] = cid
        cluster_role[cid] = rid
        role_clusters[rid].append(cid)
    offsets = np.load(root / "indices/cluster_offsets.npy", mmap_mode="r", allow_pickle=False)
    rows = np.load(root / "indices/cluster_rows.npy", mmap_mode="r", allow_pickle=False)
    smiles = [None] * len(lookup)
    for smi, row in lookup.values():
        if not 0 <= row < len(smiles) or smiles[row] is not None:
            raise ValueError("Molecule row IDs are not a permutation")
        smiles[row] = smi
    cluster_mols = ClusterMembers(offsets, rows, smiles, len(cluster_role))
    uni_ids = [tid for tid in range(len(templates)) if (mask[:, tid] & UNARY).any()]
    bi = [(tid, order) for tid in range(len(templates))
          if (mask[:, tid] & R1).any() and (mask[:, tid] & R2).any() for order in (1, 2)]
    partners = {}
    for idx, (tid, order) in enumerate(bi):
        partner_roles = np.flatnonzero(mask[:, tid] & (R2 if order == 1 else R1))
        partners[idx] = sorted({cid for rid in partner_roles for cid in role_clusters[int(rid)] if cluster_mols[cid]})
    role_bi = {rid: [idx for idx, (tid, order) in enumerate(bi)
                     if mask[rid, tid] & order and partners[idx]] for rid in roles}
    role_uni = {rid: [idx for idx, tid in enumerate(uni_ids) if mask[rid, tid] & UNARY] for rid in roles}
    features = np.load(root / "molecules/features.npy", mmap_mode="r", allow_pickle=False)
    index = {
        "schema_version": 4, "mask_encoding": "R1=1,R2=2,unary=4;bitwise-or",
        "mol_lookup": lookup, "roles": roles, "n_roles": len(roles), "n_templates": len(templates),
        "n_clusters": len(cluster_role), "max_cluster_size": max(map(len, cluster_mols.values())),
        "fp_dim": features.shape[1], "template_smarts": templates,
        "role_chunk_to_cluster": role_chunk, "cluster_to_role": cluster_role,
        "role_to_clusters": dict(role_clusters), "cluster_to_mols": cluster_mols,
        "uni_template_indices": uni_ids, "role_to_uni_idxs": role_uni,
        "bi_reactions": bi, "bi_reaction_to_idx": {pair: i for i, pair in enumerate(bi)},
        "n_bi_reactions": len(bi), "bi_reaction_partner_clusters": partners,
        "role_to_bi_reaction_idxs": role_bi,
        "role_candidate_cache_v2": {rid: (set(role_bi[rid]), role_uni[rid]) for rid in roles},
    }
    return index
