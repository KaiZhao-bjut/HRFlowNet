"""Deterministic score -> TB target; length decay remains inside beta."""
from dataclasses import dataclass, asdict
import torch
from molgen.models.conditioning import ConditionBatch
from molgen.scoring.raw import RawScoreBatch
from molgen.scoring.specs import finite, measured_values, resolve_specs


@dataclass(frozen=True)
class RewardConfig:
    mode: str = "qed"
    scale: float = 1.0
    step_decay: float = 1.0
    failure_log_reward: float = -100.0
    docking_scale: float = 0.1
    qed_scale: float = 1.0
    objectives: list | tuple | None = None
    monitor_metrics: list | tuple = ()

    def __post_init__(self):
        active, monitors = resolve_specs(mode=self.mode, objectives=self.objectives,
            monitor_metrics=self.monitor_metrics, docking_scale=self.docking_scale, qed_scale=self.qed_scale)
        object.__setattr__(self, "objectives", active)
        object.__setattr__(self, "monitor_metrics", monitors)
        for name in ("scale", "docking_scale", "qed_scale"):
            if finite(getattr(self, name), name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not 0 < finite(self.step_decay, "step_decay") <= 1:
            raise ValueError("step_decay must be in (0,1]")
        if finite(self.failure_log_reward, "failure_log_reward") >= 0:
            raise ValueError("failure_log_reward must be finite and negative")

    @property
    def objective_names(self):
        return tuple(spec.name for spec in self.objectives)

    @property
    def metric_names(self):
        return tuple(spec.name for spec in self.objectives + self.monitor_metrics)

    def to_dict(self):
        payload = asdict(self)
        payload["objectives"] = list(payload["objectives"])
        payload["monitor_metrics"] = list(payload["monitor_metrics"])
        return dict(**payload, length_formula="beta * log(scale * weighted_properties * step_decay**k)")


@dataclass
class RewardBatch:
    values: torch.Tensor
    failed_mask: torch.Tensor
    log_targets: torch.Tensor
    records: list
    condition_input: torch.Tensor
    partition_input: torch.Tensor
    batch_id: str | None


class RewardTransform:
    def __init__(self, config=None, *, device="cpu"):
        self.config = config or RewardConfig()
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())

    def __call__(self, raw, reaction_counts, conditions):
        if not isinstance(raw, RawScoreBatch) or not isinstance(conditions, ConditionBatch):
            raise TypeError("Expected RawScoreBatch and ConditionBatch")
        if raw.objective_names != self.config.objective_names:
            raise ValueError("Objective order mismatch")
        counts = reaction_counts.detach().cpu().tolist()
        size, width = len(raw.records), len(raw.objective_names)
        if len(counts) != size or any(type(k) is not int or k < 0 for k in counts):
            raise ValueError("Reaction counts mismatch")
        if conditions.weights.shape != (size, width) or conditions.weights.device != self.device:
            raise ValueError("Conditions shape/device mismatch")
        records = []
        for index, (source, count) in enumerate(zip(raw.records, counts)):
            if source["sample_index"] != index:
                raise ValueError("Raw score sample order mismatch")
            row = dict(source, reaction_count=count, reward=[0.0]*width)
            if row["status"] == "scored":
                properties = []
                measurements = measured_values(row)
                for spec in self.config.objectives:
                    raw_value = measurements.get(spec.name)
                    status = row.get("metric_status", {}).get(spec.name, "success")
                    try:
                        if raw_value is None or status != "success":
                            raise ValueError("Missing or unsuccessful objective measurement")
                        properties.append(spec.transform.apply(raw_value))
                    except (ValueError, ArithmeticError) as error:
                        row.update(status="docking_failed" if spec.scorer == "docking" else "scoring_failed",
                                   error=f"{spec.name}: {error}")
                        break
                if row["status"] == "scored":
                    multiplier = self.config.scale*self.config.step_decay**count
                    row["reward"] = [value*multiplier for value in properties]
            records.append(row)
        values = torch.tensor([r["reward"] for r in records], dtype=torch.float32, device=self.device).reshape(size, width)
        failed = torch.tensor([r["status"] != "scored" for r in records], dtype=torch.bool, device=self.device)
        if not torch.isfinite(values).all():
            raise FloatingPointError("Nonfinite reward")
        scalar = (values*conditions.weights).sum(-1)
        targets = (conditions.beta*scalar.clamp(min=1e-20).log()).clamp(min=self.config.failure_log_reward)
        targets = targets.masked_fill(failed, self.config.failure_log_reward)
        if not torch.isfinite(targets).all():
            raise FloatingPointError("Nonfinite TB targets")
        for row, target in zip(records, targets.detach().cpu().tolist()):
            row["log_target"] = target
        return RewardBatch(values, failed, targets, records, conditions.policy_input,
                           conditions.partition_input, raw.batch_id)
