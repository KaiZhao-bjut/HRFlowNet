"""Validated behavior sampling parameters; all real-valued fields become floats."""
from dataclasses import dataclass, asdict
import math
import torch
from molgen.generation.state import Stage


@dataclass(frozen=True)
class SamplingConfig:
    mixed_sampling: bool = False
    exploit_ratio: float = 1.0
    cluster_temp_exploit: float = 1.0
    cluster_eps_exploit: float = 0.05
    cluster_temp_explore: float = 2.0
    cluster_eps_explore: float = 0.5
    rxn_temp_exploit: float = 1.0
    rxn_eps_exploit: float = 0.05
    rxn_temp_explore: float = 1.5
    rxn_eps_explore: float = 0.2
    mol_temp_exploit: float = 1.0
    mol_eps_exploit: float = 0.05
    mol_temp_explore: float = 1.2
    mol_eps_explore: float = 0.1

    def __post_init__(self):
        if type(self.mixed_sampling) is not bool:
            raise ValueError("mixed_sampling 必须为 bool")
        for name, value in asdict(self).items():
            if name == "mixed_sampling":
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} 必须为有限数值")
            value = float(value)
            if ("temp" in name and value <= 0) or ("temp" not in name and not 0 <= value <= 1):
                raise ValueError(f"{name} 超出范围")
            object.__setattr__(self, name, value)

    def to_dict(self): return asdict(self)

    def parameters_for(self, stages, batch_size, device):
        cutoff = int(batch_size*self.exploit_ratio) if self.mixed_sampling else batch_size
        temps, eps = [], []
        for i, stage in enumerate(stages):
            # Original Stage 1 uses the molecule exploration parameters.
            kind = "cluster" if stage == Stage.INITIAL_CLUSTER else (
                "rxn" if stage == Stage.REACTION else "mol")
            branch = "exploit" if i < cutoff else "explore"
            temps.append(getattr(self, f"{kind}_temp_{branch}"))
            eps.append(getattr(self, f"{kind}_eps_{branch}"))
        return (torch.tensor(temps, device=device, dtype=torch.float32),
                torch.tensor(eps, device=device, dtype=torch.float32))
