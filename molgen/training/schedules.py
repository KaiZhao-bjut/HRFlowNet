"""Original exploration phases, determined by completed iteration index."""
from copy import deepcopy


class SamplingSchedule:
    def __init__(self, configuration, total_iterations):
        self.configuration = deepcopy(configuration)
        self.total_iterations = total_iterations

    def to_dict(self):
        return dict(schedule="original_three_phase", iterations=self.total_iterations, **self.configuration)

    def at(self, iteration):
        from molgen.generation.config import SamplingConfig
        cfg = self.configuration
        parameters = {k: v for k, v in cfg.items() if k not in {"enabled", "exploration_phase", "balanced_phase"}}
        start = int(self.total_iterations*cfg["exploration_phase"])
        end = int(self.total_iterations*cfg["balanced_phase"])
        ratio = 0.5 if cfg["enabled"] and iteration < end else 1.0
        progress = 0.0 if iteration < start else (1.0 if iteration >= end else (iteration-start)/(end-start))
        for kind in ("cluster", "rxn", "mol"):
            for field in ("temp", "eps"):
                a, b = f"{kind}_{field}_explore", f"{kind}_{field}_exploit"
                parameters[a] += (parameters[b]-parameters[a])*progress
        return SamplingConfig(mixed_sampling=cfg["enabled"], exploit_ratio=ratio, **parameters)


def sample_conditions(config, size, objectives, device):
    import torch
    from molgen.models.conditioning import ConditionBatch
    if config["weights"] is None:
        alpha = torch.full((objectives,), float(config["dirichlet_alpha"]), device=device)
        weights = torch.distributions.Dirichlet(alpha).sample((size,))
    else:
        weights = torch.tensor(config["weights"], dtype=torch.float32, device=device).expand(size, -1)
    if config["fixed_beta"] is None:
        beta = torch.rand(size, device=device)*(config["beta_max"]-config["beta_min"])+config["beta_min"]
    else:
        beta = torch.full((size,), float(config["fixed_beta"]), device=device)
    return ConditionBatch(weights, beta, config["policy_beta_bounds"])
