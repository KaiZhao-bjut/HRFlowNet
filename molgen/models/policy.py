"""Compact original policy: molecule/unary/stop share the Stage 2 softmax."""
import torch
import torch.nn as nn

from molgen.models.graph_encoder import QueryTower
from molgen.models.feature_encoder import KeyTower
from molgen.data.contracts import ChemicalData
from molgen.generation.actions import ActionLayout


def _make_film(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    film = nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.LeakyReLU(),
        nn.Linear(hidden_dim, out_dim * 2),
    )
    nn.init.zeros_(film[-1].weight)
    with torch.no_grad():
        film[-1].bias[:out_dim].fill_(1.0)
        film[-1].bias[out_dim:].fill_(0.0)
    return film


def _scaled_dot(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    return torch.matmul(q, k.t()) / (q.shape[-1] ** 0.5)


class HierarchicalPolicyModule(nn.Module):
    DATA_BUFFERS = ("bi_reaction_feats", "uni_r1_feats", "uni_prod_feats", "cluster_feats")

    def __init__(
        self,
        data_manager:        ChemicalData,
        hidden_dim:          int   = 256,
        output_dim:          int   = 256,
        num_layers:          int   = 4,
        num_heads:           int   = 4,
        dropout:             float = 0.1,
        cond_dim:            int   = 0,
    ):
        super().__init__()

        self.dm         = data_manager
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.cond_dim   = cond_dim
        self.architecture = dict(hidden_dim=hidden_dim, output_dim=output_dim, num_layers=num_layers,
                                 num_heads=num_heads, dropout=dropout, cond_dim=cond_dim)

        self.n_bi_reactions   = data_manager.n_bi_reactions
        self.n_uni            = data_manager.n_uni_templates
        self.n_clusters       = data_manager.n_clusters
        self.max_cluster_size = data_manager.max_cluster_size

        self.layout = ActionLayout(self.n_bi_reactions, self.n_uni, self.n_clusters, self.max_cluster_size)
        self.layout.bind(self)
        if min(hidden_dim, output_dim, num_layers, num_heads) < 1 or not 0 <= dropout < 1:
            raise ValueError("网络维度和 dropout 无效")

        self.query_tower = QueryTower(
            hidden_dim = hidden_dim,
            num_layers = num_layers,
            num_heads  = num_heads,
            output_dim = output_dim,
            dropout    = dropout,
            cond_dim   = cond_dim,
        )

        self.struct_encoder = KeyTower(
            input_dim   = data_manager.fp_dim,
            hidden_dims = [hidden_dim * 2, hidden_dim],
            output_dim  = output_dim,
            dropout     = dropout,
            normalize   = False,
        )

        self.bi_reaction_encoder = nn.Sequential(
            nn.Linear(data_manager.bi_reaction_feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )
        self.register_buffer('bi_reaction_feats', data_manager.bi_reaction_feats, persistent=False)

        # Unary and stop scores use the unmodulated query.
        self.uni_key_encoder = nn.Sequential(
            nn.Linear(data_manager.template_fp_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )
        self.register_buffer('uni_r1_feats', data_manager.uni_template_r1_feats, persistent=False)
        self.register_buffer('uni_prod_feats', data_manager.uni_template_prod_feats, persistent=False)

        self.film_rxn_to_cluster = _make_film(
            data_manager.bi_reaction_feat_dim, hidden_dim, output_dim
        )
        self.film_rxn_to_mol = _make_film(
            data_manager.bi_reaction_feat_dim, hidden_dim, output_dim
        )

        self.register_buffer('cluster_feats', data_manager.cluster_feats, persistent=False)
        self.film_cluster_to_mol = _make_film(
            data_manager.cluster_feat_dim, hidden_dim, output_dim
        )

        self.exit_evaluator = nn.Sequential(
            nn.Linear(output_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

        self.bi_bias  = nn.Parameter(torch.zeros(self.n_bi_reactions))
        self.uni_bias = nn.Parameter(torch.zeros(self.n_uni))


    def get_cluster_keys(self, device, indices=None):
        features = self.cluster_feats if indices is None else self.cluster_feats[indices]
        return self.struct_encoder(features.to(device))

    def forward(self, states, cond=None):
        """Return one compact logit vector per sample, aligned with legal_actions."""
        from molgen.generation.distributions import CompactLogits
        from molgen.generation.state import Stage
        device = states.device
        state_rows = states.tensor.detach().cpu().tolist()
        active = [i for i, row in enumerate(state_rows) if row[0] != Stage.TERMINAL]
        if self.cond_dim and (cond is None or tuple(cond.shape) != (len(state_rows), self.cond_dim)):
            raise ValueError("缺少条件或条件 shape 不匹配")
        if self.cond_dim and len(active) < len(state_rows) and not torch.isfinite(cond).all():
            raise ValueError("条件含 NaN/Inf")
        query = None
        if len(active) == len(state_rows) and active:
            query = self.query_tower(states.mols, device, cond=cond)
        elif active:
            active_cond = cond[active] if self.cond_dim else None
            query = self.query_tower([states.mols[i] for i in active], device, cond=active_cond)

        encoded, rows, actions = {}, [], []
        query_row = 0
        for i, (stage, tid, order, cid, bi, steps) in enumerate(state_rows):
            ids = states.legal_actions[i]
            if stage == Stage.TERMINAL:
                rows.append(torch.zeros(1, device=device))
                actions.append((self.exit_idx,))
                continue
            q = query[query_row:query_row+1]
            query_row += 1
            if not len(ids):
                raise ValueError("活跃状态没有合法动作")
            if stage in (Stage.REACTION, Stage.PARTNER_CLUSTER) and tuple(ids) == (self.exit_idx,):
                rows.append(q.sum(dim=-1) * 0)
                actions.append(ids)
                continue
            if stage in (Stage.INITIAL_CLUSTER, Stage.PARTNER_CLUSTER):
                cache_id = ("clusters", -1 if stage == Stage.INITIAL_CLUSTER else bi)
                if cache_id not in encoded:
                    cids = torch.tensor([a-self.cluster_start for a in ids], device=device)
                    encoded[cache_id] = self.get_cluster_keys(device, cids)
                if stage == Stage.PARTNER_CLUSTER:
                    gamma, shift = self.film_rxn_to_cluster(self.bi_reaction_feats[bi:bi+1]).chunk(2, dim=-1)
                    q = gamma*q + shift
                scores = _scaled_dot(q, encoded[cache_id]).squeeze(0)
            elif stage == Stage.REACTION:
                if "bi" not in encoded:
                    encoded["bi"] = self.bi_reaction_encoder(self.bi_reaction_feats)
                values = []
                for action in ids:
                    index = action-self.bi_start
                    value = _scaled_dot(q, encoded["bi"][index:index+1]).reshape(()) + self.bi_bias[index]
                    values.append(value)
                scores = torch.stack(values)
            elif stage == Stage.MOLECULE:
                mol_scores = None
                if any(self.mol_start <= a < self.mol_end for a in ids):
                    if ("mol", cid) not in encoded:
                        _, features = self.dm.get_cluster_data(cid)
                        encoded["mol", cid] = self.struct_encoder(features.to(device))
                    q_mod = q
                    if tid >= 0:
                        gamma, shift = self.film_rxn_to_mol(self.bi_reaction_feats[bi:bi+1]).chunk(2, dim=-1)
                        q_mod = gamma*q_mod + shift
                        gamma, shift = self.film_cluster_to_mol(self.cluster_feats[cid:cid+1]).chunk(2, dim=-1)
                        q_mod = gamma*q_mod + shift
                    mol_scores = _scaled_dot(q_mod, encoded["mol", cid]).squeeze(0)
                values = []
                for action in ids:
                    if action == self.exit_idx:
                        value = self.exit_evaluator(q).reshape(())
                    elif self.uni_start <= action < self.uni_end:
                        if "uni" not in encoded:
                            encoded["uni"] = self.uni_key_encoder(torch.cat((self.uni_r1_feats, self.uni_prod_feats), dim=-1))
                        index = action-self.uni_start
                        value = _scaled_dot(q, encoded["uni"][index:index+1]).reshape(()) + self.uni_bias[index]
                    else:
                        value = mol_scores[action-self.mol_start]
                    values.append(value)
                scores = torch.stack(values)
            else:
                raise ValueError(f"未知阶段 {stage}")
            if scores.shape != (len(ids),):
                raise ValueError("logits 与紧凑动作集合不对齐")
            rows.append(scores)
            actions.append(ids)
        return CompactLogits(rows, actions)
