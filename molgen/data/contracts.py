"""Structural typing keeps environment/policy independent of storage details."""
from typing import Protocol


class ChemicalData(Protocol):
    n_bi_reactions: int
    n_uni_templates: int
    n_clusters: int
    max_cluster_size: int
    fp_dim: int
    cluster_feat_dim: int
    template_fp_dim: int
    bi_reaction_feat_dim: int
    bi_reaction_feats: object
    cluster_feats: object
    uni_template_r1_feats: object
    uni_template_prod_feats: object
    uni_template_indices: list

    def get_matching_roles(self, mol): ...
    def get_candidate_reactions(self, roles): ...
    def get_valid_clusters_for_bi_reaction(self, index): ...
    def get_bi_reaction_info(self, index): ...
    def get_cluster_size(self, index): ...
    def get_cluster_member(self, index, position): ...
    def get_cluster_data(self, index): ...
    def execute_reaction(self, mol1, mol2, template_id, is_unimolecular=False): ...
