"""Validate runtime indices against numeric matrices, without executing reactions."""
import numpy as np


def validate_index(index, mol_features, cluster_features, roles, templates, mask):
    if index.get("schema_version") != 4:
        raise ValueError("仅支持 v4 数据，请用 prepare_data.py 重新构建")
    if index["roles"] != roles or index["template_smarts"] != templates:
        raise ValueError("索引中的模板/角色与目录文件不一致")
    nr, nt, nc = len(roles), len(templates), len(cluster_features)
    if not nr or not nt or not nc or set(roles) != set(range(nr)):
        raise ValueError("角色/模板/簇不能为空，角色编号必须连续")
    if (index["n_roles"], index["n_templates"], index["n_clusters"]) != (nr, nt, nc):
        raise ValueError("索引声明的大小不一致")
    if mask.dtype != np.uint8 or mask.shape != (nr, nt) or np.any(mask > 4):
        raise ValueError("mask 必须使用 v2 的 R1=1, R2=2, uni=4 编码")
    if mol_features.ndim != 2 or cluster_features.ndim != 2 or not len(mol_features):
        raise ValueError("空或错误维度的特征矩阵")
    if mol_features.dtype != np.float32 or cluster_features.dtype != np.float32:
        raise ValueError("分子和簇特征必须为 float32")
    if mol_features.shape[1] != cluster_features.shape[1] or mol_features.shape[1] != index["fp_dim"]:
        raise ValueError("分子/簇特征维度不一致")
    lookup = index["mol_lookup"]
    if len(lookup) != len(mol_features) or sorted(int(row) for _, row in lookup.values()) != list(range(len(mol_features))):
        raise ValueError("分子行号不完整或重复")
    if set(index["cluster_to_mols"]) != set(range(nc)) or set(index["cluster_to_role"]) != set(range(nc)):
        raise ValueError("簇编号不连续或含空簇")
    expected_role_clusters = {rid: [] for rid in roles}
    for cid in range(nc):
        rid = index["cluster_to_role"][cid]
        if rid not in roles:
            raise ValueError("未知簇角色")
        expected_role_clusters[rid].append(cid)
    # Group by role and stamp rows: O(molecules) numeric memory instead of a
    # Python tuple set containing every overlapping role membership.
    seen = np.full(len(mol_features), -1, dtype=np.int64)
    maximum = 0
    for cid in (cid for group in expected_role_clusters.values() for cid in group):
        members = index["cluster_to_mols"][cid]
        rid = index["cluster_to_role"][cid]
        if rid not in roles or not members:
            raise ValueError("簇角色未知或簇为空")
        maximum = max(maximum, len(members))
        rows = members.rows
        if len(np.unique(rows)) != len(rows) or np.any(seen[rows] == rid):
            raise ValueError("同角色成员重复")
        seen[rows] = rid
    if maximum != index["max_cluster_size"]:
        raise ValueError("最大簇大小不一致")
    for (rid, chunk), cid in index["role_chunk_to_cluster"].items():
        if chunk < 0 or index["cluster_to_role"].get(cid) != rid:
            raise ValueError("role/chunk/cid 不一致")
    if len(index["role_chunk_to_cluster"]) != nc or set(index["role_chunk_to_cluster"].values()) != set(range(nc)):
        raise ValueError("role/chunk 映射不完整")
    if any(sorted(index["role_to_clusters"].get(rid, [])) != cids for rid, cids in expected_role_clusters.items()):
        raise ValueError("role_to_clusters 不一致")
    uni = [tid for tid in range(nt) if (mask[:, tid] & 4).any()]
    bi = [(tid, order) for tid in range(nt) if (mask[:, tid] & 1).any() and (mask[:, tid] & 2).any() for order in (1, 2)]
    if index["uni_template_indices"] != uni or index["bi_reactions"] != bi or index["n_bi_reactions"] != len(bi):
        raise ValueError("反应路由不一致")
    if index["bi_reaction_to_idx"] != {pair: i for i, pair in enumerate(bi)}:
        raise ValueError("反应反向索引不一致")
    partners = {}
    for i, (tid, order) in enumerate(bi):
        partner_roles = set(map(int, np.flatnonzero(mask[:, tid] & (2 if order == 1 else 1))))
        partners[i] = sorted(cid for rid in partner_roles for cid in expected_role_clusters[rid])
    if index["bi_reaction_partner_clusters"] != partners:
        raise ValueError("伙伴簇路由不一致")
    for rid in roles:
        expected_bi = [i for i, (tid, order) in enumerate(bi) if mask[rid, tid] & order and partners[i]]
        expected_uni = [i for i, tid in enumerate(uni) if mask[rid, tid] & 4]
        if index["role_to_bi_reaction_idxs"].get(rid) != expected_bi or index["role_to_uni_idxs"].get(rid) != expected_uni:
            raise ValueError("角色反应路由不一致")
        if index["role_candidate_cache_v2"].get(rid) != (set(expected_bi), expected_uni):
            raise ValueError("角色候选缓存不一致")
