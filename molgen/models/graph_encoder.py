"""Molecular graph query encoder with conditional virtual nodes and graph LayerNorm."""

import torch
import torch.nn as nn
import torch_geometric.nn as gnn
from torch_geometric.nn import TransformerConv, GENConv, global_mean_pool
from torch_geometric.data import Data, Batch
from torch_geometric.utils import add_self_loops
from rdkit import Chem
from rdkit.Chem import BondType, ChiralType
from typing import Optional, List


class MolGraphFeaturizer:

    ATOMS = ["B", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"]
    CHARGES = [-1, 0, 1]
    CHIRALS = [
        ChiralType.CHI_UNSPECIFIED,
        ChiralType.CHI_TETRAHEDRAL_CW,
        ChiralType.CHI_TETRAHEDRAL_CCW,
    ]
    BONDS = [
        BondType.SINGLE,
        BondType.DOUBLE,
        BondType.TRIPLE,
        BondType.AROMATIC,
    ]

    node_dim = len(ATOMS) + len(CHIRALS) + len(CHARGES) + 2 + 2
    edge_dim = len(BONDS)

    @classmethod
    def mol_to_graph(cls, mol: Optional[Chem.Mol]) -> Data:
        if mol is None:
            return cls._dummy_graph()
        try:
            n_atoms = mol.GetNumAtoms()
            if n_atoms == 0:
                raise ValueError("分子图不能为空")

            x = torch.zeros(n_atoms, cls.node_dim, dtype=torch.float32)
            for atom in mol.GetAtoms():
                idx = atom.GetIdx()
                offset = 0

                symbol = atom.GetSymbol()
                if symbol in cls.ATOMS:
                    x[idx, offset + cls.ATOMS.index(symbol)] = 1.0
                offset += len(cls.ATOMS)

                chiral = atom.GetChiralTag()
                if chiral in cls.CHIRALS:
                    x[idx, offset + cls.CHIRALS.index(chiral)] = 1.0
                offset += len(cls.CHIRALS)

                charge = atom.GetFormalCharge()
                if charge in cls.CHARGES:
                    x[idx, offset + cls.CHARGES.index(charge)] = 1.0
                offset += len(cls.CHARGES)

                expl_h = min(atom.GetNumExplicitHs(), 1)
                x[idx, offset + expl_h] = 1.0
                offset += 2

                x[idx, offset + int(atom.GetIsAromatic())] = 1.0

            edges, edge_feats = [], []
            for bond in mol.GetBonds():
                u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                bt = bond.GetBondType()
                ef = torch.zeros(cls.edge_dim, dtype=torch.float32)
                if bt in cls.BONDS:
                    ef[cls.BONDS.index(bt)] = 1.0
                edges.extend([[u, v], [v, u]])
                edge_feats.extend([ef, ef])

            if edges:
                edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
                edge_attr = torch.stack(edge_feats)
            else:
                edge_index = torch.zeros(2, 0, dtype=torch.long)
                edge_attr = torch.zeros(0, cls.edge_dim, dtype=torch.float32)

            return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
        except (RuntimeError, ValueError) as error:
            raise ValueError("非空分子图特征化失败") from error

    @classmethod
    def _dummy_graph(cls) -> Data:
        return Data(
            x=torch.zeros(1, cls.node_dim, dtype=torch.float32),
            edge_index=torch.zeros(2, 0, dtype=torch.long),
            edge_attr=torch.zeros(0, cls.edge_dim, dtype=torch.float32),
        )

    @classmethod
    def batch_mols(cls, mols: List[Optional[Chem.Mol]], device: torch.device) -> Batch:
        data_list = [cls.mol_to_graph(m) for m in mols]
        batch = Batch.from_data_list(data_list)
        return batch.to(device)


def _mlp(n_in: int, n_hid: int, n_out: int, n_layer: int,
         act=nn.LeakyReLU, dropout: float = 0.0) -> nn.Sequential:
    """Return an MLP with a linear output. Zero hidden layers gives one projection."""
    dims = [n_in] + [n_hid] * n_layer + [n_out]
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(act())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class GraphTransformerEncoder(nn.Module):
    """Encode molecular graphs with a conditional virtual node per graph and per-graph LayerNorm."""

    def __init__(
        self,
        node_dim:   int,
        edge_dim:   int,
        hidden_dim: int   = 256,
        num_layers: int   = 4,
        num_heads:  int   = 4,
        output_dim: int   = 256,
        dropout:    float = 0.1,
        cond_dim:   int   = 0,
        ln_type:    str   = "pre",
    ):
        super().__init__()

        if ln_type not in ("pre", "post"):
            raise ValueError("ln_type 必须为 pre/post")
        self.hidden_dim     = hidden_dim
        self.output_dim     = output_dim
        self.cond_dim       = cond_dim
        self.num_layers     = num_layers
        self.ln_type        = ln_type
        self._graph_emb_dim = hidden_dim * 2

        self.x2h = _mlp(node_dim,  hidden_dim, hidden_dim, 2, nn.LeakyReLU, dropout)
        self.e2h = _mlp(edge_dim,  hidden_dim, hidden_dim, 2, nn.LeakyReLU, dropout)

        actual_cond_dim = cond_dim if cond_dim > 0 else 1
        self.c2h = _mlp(actual_cond_dim, hidden_dim, hidden_dim, 2, nn.LeakyReLU, dropout)

        self.graph2emb = nn.ModuleList()
        for _ in range(num_layers):
            self.graph2emb.extend([
                GENConv(hidden_dim, hidden_dim,
                        num_layers=1, aggr="add", norm=None),
                TransformerConv(hidden_dim * 2, hidden_dim,
                                edge_dim=hidden_dim, heads=num_heads,
                                concat=True, dropout=dropout),
                nn.Linear(num_heads * hidden_dim, hidden_dim),
                gnn.LayerNorm(hidden_dim, affine=False),        # norm1
                _mlp(hidden_dim, hidden_dim * 4, hidden_dim,
                     1, nn.LeakyReLU, dropout),
                gnn.LayerNorm(hidden_dim, affine=False),        # norm2
                nn.Linear(hidden_dim, hidden_dim * 2),          # cscale
            ])

        self.output_proj = _mlp(
            self._graph_emb_dim, hidden_dim, output_dim, 1, nn.LeakyReLU, dropout
        )

        self._init_weights()

    def _init_weights(self):
        """Initialize FiLM to unit scale and zero shift."""
        for i in range(self.num_layers):
            cscale: nn.Linear = self.graph2emb[i * 7 + 6]
            nn.init.zeros_(cscale.weight)
            nn.init.ones_(cscale.bias[:self.hidden_dim])
            nn.init.zeros_(cscale.bias[self.hidden_dim:])

    def forward(
        self,
        batch: Batch,
        cond:  Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return one embedding per graph. Supply a condition row per graph when cond_dim is positive."""
        device         = batch.x.device
        num_graphs     = int(batch.batch.max().item()) + 1
        num_real_nodes = batch.x.shape[0]

        o = self.x2h(batch.x)
        e = (self.e2h(batch.edge_attr)
             if batch.edge_attr is not None and batch.edge_attr.shape[0] > 0
             else torch.zeros(0, self.hidden_dim, device=device))

        if self.cond_dim > 0:
            if cond is None or tuple(cond.shape) != (num_graphs, self.cond_dim):
                raise ValueError("缺少条件或条件 shape 不匹配")
            if not torch.isfinite(cond).all():
                raise ValueError("条件含 NaN/Inf")
            c = self.c2h(cond)
        else:
            c = self.c2h(torch.zeros(num_graphs, 1, device=device))

        u = torch.arange(num_real_nodes, device=device)
        v = batch.batch + num_real_nodes

        aug_edge_index = torch.cat([
            batch.edge_index,
            torch.stack([u, v]),
            torch.stack([v, u]),
        ], dim=1)

        e_virtual = torch.zeros(num_real_nodes * 2, self.hidden_dim, device=device)
        e_virtual[:, 0] = 1.0
        aug_e = torch.cat([e, e_virtual], dim=0)

        aug_edge_index, aug_e = add_self_loops(aug_edge_index, aug_e, fill_value="mean")

        aug_batch = torch.cat([
            batch.batch,
            torch.arange(num_graphs, device=device),
        ], dim=0)

        o = torch.cat([o, c], dim=0)                        # [N_real + n_graphs, hidden_dim]

        for i in range(self.num_layers):
            gen, trans, linear, norm1, ff, norm2, cscale = \
                self.graph2emb[i * 7: (i + 1) * 7]

            cs = cscale(c[aug_batch])
            scale = cs[:, :self.hidden_dim]
            shift = cs[:, self.hidden_dim:]

            if self.ln_type == "post":
                agg = gen(o, aug_edge_index, aug_e)
                l_h = linear(trans(
                    torch.cat([o, agg], dim=1), aug_edge_index, aug_e
                ))
                o = norm1(o + l_h * scale + shift, aug_batch)
                o = norm2(o + ff(o), aug_batch)
            else:
                o_norm = norm1(o, aug_batch)
                agg    = gen(o_norm, aug_edge_index, aug_e)
                l_h    = linear(trans(
                    torch.cat([o_norm, agg], dim=1), aug_edge_index, aug_e
                ))
                o = o + l_h * scale + shift
                o = o + ff(norm2(o, aug_batch))

        o_real = o[:num_real_nodes]
        o_virt = o[num_real_nodes:]

        mean_pool = global_mean_pool(o_real, batch.batch)
        graph_emb = torch.cat([mean_pool, o_virt], dim=1)  # [n_graphs, hidden_dim*2]

        return self.output_proj(graph_emb)


class QueryTower(nn.Module):

    def __init__(
        self,
        hidden_dim:  int   = 256,
        num_layers:  int   = 4,
        num_heads:   int   = 4,
        output_dim:  int   = 256,
        dropout:     float = 0.1,
        cond_dim:    int   = 0,
    ):
        super().__init__()

        self.featurizer = MolGraphFeaturizer
        self.encoder = GraphTransformerEncoder(
            node_dim   = self.featurizer.node_dim,
            edge_dim   = self.featurizer.edge_dim,
            hidden_dim = hidden_dim,
            num_layers = num_layers,
            num_heads  = num_heads,
            output_dim = output_dim,
            dropout    = dropout,
            cond_dim   = cond_dim,
        )
        self.output_dim = output_dim

    def forward(
        self,
        mols:   List[Optional[Chem.Mol]],
        device: torch.device,
        cond:   Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return one query per input molecule, preserving batch order."""
        batch = self.featurizer.batch_mols(mols, device)
        return self.encoder(batch, cond)
