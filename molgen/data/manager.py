"""Read-only data service backed by one validated, relocatable data directory."""
import json
from collections import OrderedDict
from pathlib import Path
import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import AllChem
from molgen.data.bundle import load_bundle
from molgen.common.io import sha256_file
from molgen.generation.reactions import execute_reaction, ReactionConfig
from molgen.data.validation import validate_index
from molgen.data.index import read_index


class ChemicalDataManager:
    def __init__(self, data_root, device="cpu", *, verify_hashes=True, reaction_config=None, feature_cache_bytes=64*1024**2):
        if type(feature_cache_bytes) is not int or feature_cache_bytes < 0:
            raise ValueError("feature_cache_bytes must be a nonnegative integer")
        self._feature_cache = OrderedDict()
        self._cache_limit, self._cache_bytes = feature_cache_bytes, 0
        self.data_root = Path(data_root).expanduser().resolve()
        self.manifest, self.paths = load_bundle(self.data_root, verify_hashes=verify_hashes)
        self.dataset_id = sha256_file(self.data_root / "manifest.json")
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.reaction_config = reaction_config or ReactionConfig()
        scaler = json.loads(Path(self.paths["scaler"]).read_text(encoding="utf-8"))
        if scaler.get("feature_version") != 4 or scaler.get("morgan_use_chirality") is not False:
            raise ValueError("必须重建 v4 数据：恢复原版不启用手性的 Morgan 特征")
        index = read_index(self.data_root)
        with open(self.paths["role_json"], encoding="utf-8") as stream:
            roles = {int(k): v for k, v in json.load(stream).items()}
        templates = Path(self.paths["template_txt"]).read_text(encoding="utf-8").splitlines()
        self.mol_fps = np.load(self.paths["mol_npy"], mmap_mode="r", allow_pickle=False)
        cluster_array = np.load(self.paths["cluster_feat_npy"], mmap_mode="r", allow_pickle=False)
        self.role_matrix = np.load(self.paths["role_mask_npy"], allow_pickle=False)
        validate_index(index, self.mol_fps, cluster_array, roles, templates, self.role_matrix)
        for name in ("roles", "n_roles", "n_templates", "n_clusters", "max_cluster_size", "fp_dim",
                     "template_smarts", "role_chunk_to_cluster", "cluster_to_role", "role_to_clusters",
                     "cluster_to_mols", "uni_template_indices", "role_to_uni_idxs", "bi_reactions",
                     "bi_reaction_to_idx", "n_bi_reactions", "bi_reaction_partner_clusters", "role_to_bi_reaction_idxs"):
            setattr(self, name, index[name])
        self._row_ids = [None] * len(index["mol_lookup"])
        for mid, (_, row) in index["mol_lookup"].items():
            self._row_ids[row] = mid
        self._role_candidate_cache = index["role_candidate_cache_v2"]
        self.n_uni_templates = len(self.uni_template_indices)
        self.cluster_feats = torch.tensor(np.asarray(cluster_array), dtype=torch.float32)
        self.cluster_feat_dim = cluster_array.shape[1]
        self.role_patterns = {rid: Chem.MolFromSmarts(smarts) for rid, smarts in roles.items()}
        if any(pattern is None for pattern in self.role_patterns.values()):
            raise ValueError("角色 SMARTS 无法解析")
        self.templates = [AllChem.ReactionFromSmarts(smarts) for smarts in templates]
        for reaction in self.templates:
            if reaction is None:
                raise ValueError("反应 SMARTS 无法解析")
            reaction.Initialize()
            if reaction.GetNumReactantTemplates() not in (1, 2) or reaction.GetNumProductTemplates() < 1:
                raise ValueError("只支持 1/2 反应物、至少一个产物的模板")
        self.template_fp_dim = self.fp_dim
        self.role_fp_dim = self.fp_dim
        self.role_feats = torch.stack([self._pattern_fp(self.role_patterns[rid]) for rid in range(self.n_roles)])
        r1, r2, products = [], [], []
        for reaction in self.templates:
            r1.append(self._pattern_fp(reaction.GetReactantTemplate(0)))
            r2.append(self._pattern_fp(reaction.GetReactantTemplate(1)) if reaction.GetNumReactantTemplates() == 2
                      else torch.zeros(self.fp_dim))
            products.append(self._pattern_fp(reaction.GetProductTemplate(0)))
        self.template_r1_feats = torch.stack(r1)
        self.template_r2_feats = torch.stack(r2)
        self.template_prod_feats = torch.stack(products)
        self.bi_reaction_feat_dim = self.fp_dim * 2
        bi_feats = [torch.cat((products[tid], r2[tid] if order == 1 else r1[tid])) for tid, order in self.bi_reactions]
        self.bi_reaction_feats = (torch.stack(bi_feats) if bi_feats else torch.empty((0, self.bi_reaction_feat_dim)))
        ids = torch.tensor(self.uni_template_indices, dtype=torch.long)
        self.uni_template_r1_feats = self.template_r1_feats[ids]
        self.uni_template_prod_feats = self.template_prod_feats[ids]
        self.uni_template_feat_dim = self.fp_dim * 2
        self.bi_reaction_template_ids = torch.tensor([t for t, _ in self.bi_reactions], dtype=torch.long)
        self.bi_reaction_orders = torch.tensor([o for _, o in self.bi_reactions], dtype=torch.long)


    def __deepcopy__(self, memo):
        # Immutable service contract: policy/EMA share the mmap and metadata.
        memo[id(self)] = self
        return self

    def _pattern_fp(self, pattern):
        return torch.tensor(list(Chem.PatternFingerprint(pattern, fpSize=self.fp_dim)), dtype=torch.float32)

    def get_matching_roles(self, mol):
        if mol is None:
            return []
        return [rid for rid, pattern in self.role_patterns.items() if mol.HasSubstructMatch(pattern)]

    def get_candidate_reactions(self, current_roles):
        bi, uni = set(), set()
        for rid in current_roles:
            if rid not in self.roles:
                raise ValueError(f"未知角色: {rid}")
            b, u = self._role_candidate_cache[rid]
            bi.update(b)
            uni.update(u)
        return bi, sorted(uni)

    def get_valid_clusters_for_bi_reaction(self, index):
        return list(self.bi_reaction_partner_clusters[index])

    def get_bi_reaction_info(self, index):
        if not 0 <= index < self.n_bi_reactions:
            raise IndexError(index)
        return self.bi_reactions[index]

    def get_cluster_size(self, index):
        return len(self.cluster_to_mols[index])


    def get_cluster_member(self, index, position):
        smi, row = self.cluster_to_mols[index][position]
        return {"mol_id": self._row_ids[row], "smiles": smi, "npy_row_idx": row,
                "cluster_id": index, "position": position, "role_id": self.cluster_to_role[index]}

    def get_cluster_data(self, index):
        if self.mol_fps is None:
            raise RuntimeError("数据服务已关闭")
        members = self.cluster_to_mols[index]
        rows = members.rows
        features = self._feature_cache.get(index)
        if features is not None:
            self._feature_cache.move_to_end(index)
        else:
            features = torch.from_numpy(self.mol_fps[rows])
            size = features.numel()*features.element_size()
            if size <= self._cache_limit:
                while self._feature_cache and self._cache_bytes+size > self._cache_limit:
                    _, expired = self._feature_cache.popitem(last=False)
                    self._cache_bytes -= expired.numel()*expired.element_size()
                self._feature_cache[index] = features
                self._cache_bytes += size
        # Cached raw CPU features are immutable inputs, never encoded keys or
        # autograd graphs. Policy/EMA may share them without stale gradients.
        return [smi for smi, _ in members], features


    def close(self):
        # Drop our mmap reference. Callers must not retain raw views after close.
        self.mol_fps = None
        self.cluster_to_mols = {}
        self._feature_cache.clear()
        self._cache_bytes = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def execute_reaction(self, mol1, mol2, template_id, is_unimolecular=False):
        if not 0 <= template_id < self.n_templates:
            raise IndexError(f"未知模板: {template_id}")
        reactants = (mol1,) if is_unimolecular else (mol1, mol2)
        return execute_reaction(self.templates[template_id], reactants, self.reaction_config)
