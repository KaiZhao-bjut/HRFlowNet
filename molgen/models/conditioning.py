"""One validated source for policy, partition model, reward and persisted conditions."""
from dataclasses import dataclass
import math
import torch


@dataclass(frozen=True)
class ConditionBatch:
    weights: torch.Tensor
    beta: torch.Tensor
    policy_beta_bounds: tuple | None = None

    def __post_init__(self):
        if not isinstance(self.weights, torch.Tensor) or not isinstance(self.beta, torch.Tensor):
            raise TypeError("条件必须为张量")
        if not self.weights.is_floating_point() or not self.beta.is_floating_point():
            raise ValueError("条件须为浮点张量")
        weights = self.weights.detach().to(dtype=torch.float32).clone()
        beta = self.beta.detach().to(dtype=torch.float32).clone()
        if weights.ndim != 2 or not len(weights) or beta.shape != weights.shape[:1]:
            raise ValueError("条件须为 weights[B,O] 与 beta[B]")
        if not weights.is_floating_point() or not beta.is_floating_point() or weights.device != beta.device:
            raise ValueError("条件须为同设备浮点张量")
        if not torch.isfinite(weights).all() or not torch.isfinite(beta).all() or (weights < 0).any() or (beta < 0).any():
            raise ValueError("条件须有限且非负")
        if not torch.allclose(weights.sum(-1), torch.ones_like(beta), atol=1e-6):
            raise ValueError("目标权重之和须为 1")
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "beta", beta)
        if self.policy_beta_bounds is not None:
            low, high = self.policy_beta_bounds
            if not math.isfinite(low) or not math.isfinite(high) or low < 0 or high <= low:
                raise ValueError("Invalid policy beta normalization bounds")
            if ((beta < low) | (beta > high)).any():
                raise ValueError("Beta is outside policy normalization bounds")
            object.__setattr__(self, "policy_beta_bounds", (float(low), float(high)))

    def __len__(self): return len(self.beta)

    @property
    def policy_input(self):
        beta = self.beta
        if self.policy_beta_bounds is not None:
            low, high = self.policy_beta_bounds
            beta = (beta-low)/(high-low)
        return torch.cat((self.weights, beta[:, None]), dim=-1)

    @property
    def partition_input(self):
        """Original logZ convention: raw beta, from the same condition object."""
        return torch.cat((self.weights, self.beta[:, None]), dim=-1)

    @classmethod
    def default(cls, size, objectives, device):
        return cls(torch.full((size, objectives), 1.0/objectives, device=device),
                   torch.ones(size, device=device))
