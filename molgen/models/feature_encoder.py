"""Shared molecule/cluster feature MLP with optional LayerNorm."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class KeyTower(nn.Module):
    """Map fingerprints to keys for scaled dot products, with optional L2 normalization."""

    def __init__(
        self,
        input_dim:      int         = 1202,
        hidden_dims:    List[int]   = None,
        output_dim:     int         = 256,
        dropout:        float       = 0.1,
        use_layer_norm: bool        = True,
        normalize:      bool        = False,
    ):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [512, 256]

        self.input_dim  = input_dim
        self.output_dim = output_dim
        self.normalize  = normalize

        layers   = []
        prev_dim = input_dim

        for h in hidden_dims:
            layers.append(nn.Linear(prev_dim, h))
            if use_layer_norm:
                layers.append(nn.LayerNorm(h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = h

        layers.append(nn.Linear(prev_dim, output_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map feature rows to key vectors of shape (N, output_dim)."""
        emb = self.mlp(x)
        if self.normalize:
            return F.normalize(emb, p=2, dim=-1)
        return emb
