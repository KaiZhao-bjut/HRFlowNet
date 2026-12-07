"""Factories for reusable components; training control flow stays outside."""
from dataclasses import dataclass, field
from molgen.generation.reactions import ReactionConfig


@dataclass(frozen=True)
class ModelConfig:
    pb_mode: str = "none"
    pb_workers: int = 1
    pb_cache_size: int = 65536
    num_objectives: int = 1
    max_reaction_steps: int = 6
    min_reaction_steps: int = 0
    minimum_policy: str = "soft"
    hidden_dim: int = 256
    output_dim: int = 256
    num_layers: int = 4
    num_heads: int = 4
    dropout: float = 0.1
    sampling_tau: float = 0.0
    chemistry: ReactionConfig = field(default_factory=ReactionConfig)

    def __post_init__(self):
        for name in ("num_objectives", "hidden_dim", "output_dim", "num_layers", "num_heads"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} 须为正整数")
        if any(type(n) is not int or n < 0 for n in (self.min_reaction_steps, self.max_reaction_steps)) or self.min_reaction_steps > self.max_reaction_steps:
            raise ValueError("反应步数范围无效")
        if not 0 <= self.dropout < 1 or not 0 <= self.sampling_tau < 1:
            raise ValueError("dropout 或 EMA tau 无效")
        if self.pb_mode not in {"none", "uniform"}:
            raise ValueError("pb_mode 仅支持 none 或 uniform")
        if type(self.pb_workers) is not int or self.pb_workers < 1:
            raise ValueError("pb_workers 须为正整数")
        if type(self.pb_cache_size) is not int or self.pb_cache_size < 0:
            raise ValueError("pb_cache_size 须为非负整数")
        if self.minimum_policy not in {"soft", "strict"} or not isinstance(self.chemistry, ReactionConfig):
            raise ValueError("最小次数/化学配置无效")


def create_model(data_root, config, *, device="cpu"):
    from molgen.data.manager import ChemicalDataManager
    from molgen.generation.environment import HierarchicalChemicalEnv
    from molgen.models.policy import HierarchicalPolicyModule
    from molgen.generation.sampler import GFlowNetModel
    from molgen.training.objective import ConditionalLogZ
    dm = ChemicalDataManager(data_root, device=device, reaction_config=config.chemistry)
    try:
        env = HierarchicalChemicalEnv(dm, max_steps=config.max_reaction_steps, device=dm.device,
                                      minimum_policy=config.minimum_policy)
        policy = HierarchicalPolicyModule(dm, hidden_dim=config.hidden_dim, output_dim=config.output_dim,
            num_layers=config.num_layers, num_heads=config.num_heads, dropout=config.dropout,
            cond_dim=config.num_objectives + 1).to(dm.device)
        log_z = ConditionalLogZ(config.num_objectives).to(dm.device)
        return GFlowNetModel(env, policy, log_z, max_steps=config.max_reaction_steps,
            min_steps=config.min_reaction_steps, device=dm.device, sampling_tau=config.sampling_tau,
            pb_mode=config.pb_mode, pb_workers=config.pb_workers, pb_cache_size=config.pb_cache_size,
            owns_data_manager=True)
    except BaseException:
        dm.close()
        raise
