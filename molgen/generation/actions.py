"""Single source of action offsets for environment and policy."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ActionLayout:
    n_bi_reactions: int
    n_uni: int
    n_clusters: int
    max_cluster_size: int

    def __post_init__(self):
        values = (self.n_bi_reactions, self.n_uni, self.n_clusters, self.max_cluster_size)
        if any(type(x) is not int or x < 0 for x in values) or min(values[2:]) < 1:
            raise ValueError("动作大小无效；必须至少有一个非空簇")

    def offsets(self):
        bi_end = self.n_bi_reactions
        uni_end = bi_end + self.n_uni
        cluster_end = uni_end + self.n_clusters
        mol_end = cluster_end + self.max_cluster_size
        return dict(bi_start=0, bi_end=bi_end, uni_start=bi_end, uni_end=uni_end,
                    cluster_start=uni_end, cluster_end=cluster_end, mol_start=cluster_end,
                    mol_end=mol_end, exit_idx=mol_end, n_actions=mol_end + 1)

    def bind(self, obj, *, include_n_actions=True):
        for name, value in self.offsets().items():
            if include_n_actions or name != "n_actions":
                setattr(obj, name, value)
