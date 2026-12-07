"""Objective configuration and record helpers; no scientific imports.

An objective defines a raw measurement and a nonnegative utility transform.
Monitor measurements never determine training success or condition dimensions.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass, field
import json
import math
import re


BUILTIN_METRICS = frozenset({"docking", "qed", "mw", "logp", "tpsa", "hbd", "hba", "rotatable_bonds"})


def finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


@dataclass(frozen=True)
class TransformSpec:
    kind: str = "linear"
    direction: str = "maximize"
    scale: float = 1.0
    offset: float = 0.0
    center: float = 0.0
    width: float = 1.0
    min_value: float | None = None
    max_value: float | None = None
    min_inclusive: bool = True
    max_inclusive: bool = True

    def __post_init__(self):
        if self.kind not in {"linear", "sigmoid", "gaussian"}:
            raise ValueError("Transform kind must be linear, sigmoid or gaussian")
        if self.direction not in {"maximize", "minimize"}:
            raise ValueError("Transform direction must be maximize or minimize")
        for key in ("scale", "offset", "center", "width"):
            finite(getattr(self, key), key)
        if self.scale <= 0 or self.width <= 0:
            raise ValueError("Transform scale and width must be positive")
        for key in ("min_value", "max_value"):
            if getattr(self, key) is not None:
                finite(getattr(self, key), key)
        if self.min_value is not None and self.max_value is not None and self.min_value > self.max_value:
            raise ValueError("Transform bounds are reversed")
        if type(self.min_inclusive) is not bool or type(self.max_inclusive) is not bool:
            raise ValueError("Transform bound inclusivity must be boolean")
        if (self.min_value is not None and self.min_value == self.max_value and
                not (self.min_inclusive and self.max_inclusive)):
            raise ValueError("Transform domain is empty")
        # Do not silently ignore knobs which belong to a different transform.
        if self.kind == "linear" and (self.center != 0 or self.width != 1):
            raise ValueError("linear uses offset, not center/width")
        if self.kind != "linear" and self.offset != 0:
            raise ValueError("Only linear uses offset")
        if self.kind == "gaussian" and self.direction != "maximize":
            raise ValueError("gaussian targets center; direction must remain maximize")

    def apply(self, raw):
        finite(raw, "Raw score")
        if self.min_value is not None and (raw < self.min_value or (raw == self.min_value and not self.min_inclusive)):
            raise ValueError("Raw score below allowed domain")
        if self.max_value is not None and (raw > self.max_value or (raw == self.max_value and not self.max_inclusive)):
            raise ValueError("Raw score above allowed domain")
        sign = 1 if self.direction == "maximize" else -1
        if self.kind == "linear":
            value = self.scale * (sign * raw + self.offset)
        elif self.kind == "sigmoid":
            x = sign * ((raw - self.center) / self.width)
            # Stable on large positive and negative descriptor values.
            value = self.scale / (1 + math.exp(-x)) if x >= 0 else self.scale * math.exp(x) / (1 + math.exp(x))
        else:
            x = (raw - self.center) / self.width
            value = self.scale * math.exp(-0.5 * x * x)
        if not math.isfinite(value) or value < 0:
            raise ValueError("Transform must produce a finite nonnegative utility")
        return value


def default_transform(scorer, *, docking_scale=0.1, qed_scale=1.0):
    if scorer == "docking":
        return TransformSpec(direction="minimize", scale=docking_scale, max_value=0, max_inclusive=False)
    if scorer == "qed":
        return TransformSpec(scale=qed_scale, min_value=0, max_value=1)
    return TransformSpec()


@dataclass(frozen=True)
class MetricSpec:
    name: str
    scorer: str
    parameters: dict = field(default_factory=dict)
    files: dict = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", self.name):
            raise ValueError("Metric name must match [a-z][a-z0-9_]*")
        # Built-in aliases cannot change the meaning of existing docking/QED columns.
        if self.name in BUILTIN_METRICS and self.scorer != self.name:
            raise ValueError(f"Reserved metric name: {self.name}")
        if not isinstance(self.scorer, str) or (self.scorer not in BUILTIN_METRICS and not re.fullmatch(
                r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*", self.scorer)):
            raise ValueError("Scorer must be a built-in name or module:function")
        if not isinstance(self.parameters, dict) or any(not isinstance(k, str) for k in self.parameters):
            raise ValueError("Metric parameters must be an object with string keys")
        parameters = json.loads(json.dumps(self.parameters, allow_nan=False))
        if self.scorer in BUILTIN_METRICS and (self.parameters or self.files):
            raise ValueError("Built-in metrics take no parameters/files; configure docking in its own section")
        if not isinstance(self.files, dict) or any(not isinstance(k, str) or not k or not isinstance(v, str) or not v for k, v in self.files.items()):
            raise ValueError("Metric files must map parameter names to paths")
        if set(self.parameters) & set(self.files):
            raise ValueError("Metric parameters and files overlap")
        object.__setattr__(self, "parameters", parameters)
        object.__setattr__(self, "files", deepcopy(self.files))

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class ObjectiveSpec(MetricSpec):
    transform: TransformSpec = field(default_factory=TransformSpec)


def metric_spec(value, *, objective=False, docking_scale=0.1, qed_scale=1.0):
    if isinstance(value, (ObjectiveSpec if objective else MetricSpec)):
        value = value.to_dict()
    if isinstance(value, str):
        value = {"name": value}
    if not isinstance(value, dict) or "name" not in value:
        raise ValueError("Metric requires a name")
    allowed = {"name", "scorer", "parameters", "files"} | ({"transform"} if objective else set())
    if set(value) - allowed:
        raise ValueError(f"Unknown metric fields: {sorted(set(value)-allowed)}")
    payload = deepcopy(value)
    payload.setdefault("scorer", payload["name"])
    if objective:
        transform = payload.get("transform", {})
        if not isinstance(transform, dict):
            raise ValueError("Objective transform must be an object")
        defaults = asdict(default_transform(payload["scorer"], docking_scale=docking_scale, qed_scale=qed_scale))
        if transform.get("kind") == "gaussian":
            defaults["direction"] = "maximize"
        if set(transform) - set(defaults):
            raise ValueError("Unknown transform fields")
        payload["transform"] = TransformSpec(**{**defaults, **transform})
        return ObjectiveSpec(**payload)
    return MetricSpec(**payload)


def resolve_specs(*, mode="qed", objectives=None, monitor_metrics=(), docking_scale=0.1, qed_scale=1.0):
    if mode not in {"qed", "sbdd"}:
        raise ValueError("Unknown reward preset")
    for value, key in ((docking_scale, "docking_scale"), (qed_scale, "qed_scale")):
        if finite(value, key) <= 0:
            raise ValueError(f"{key} must be positive")
    if objectives is None:
        objectives = ["docking", "qed"] if mode == "sbdd" else ["qed"]
    if not isinstance(objectives, (list, tuple)) or not objectives:
        raise ValueError("At least one objective is required")
    if not isinstance(monitor_metrics, (list, tuple)):
        raise ValueError("monitor_metrics must be a list")
    active = tuple(metric_spec(v, objective=True, docking_scale=docking_scale, qed_scale=qed_scale) for v in objectives)
    monitors = tuple(metric_spec(v) for v in monitor_metrics)
    names = [v.name for v in active + monitors]
    if len(names) != len(set(names)):
        raise ValueError("Objective and monitor metric names must be unique and disjoint")
    # A single persistent backend serves docking; do not disguise duplicate calls.
    if sum(v.scorer == "docking" for v in active + monitors) > 1:
        raise ValueError("Configure docking only once")
    return active, monitors


def reward_specs(reward):
    keys = ("mode", "objectives", "monitor_metrics", "docking_scale", "qed_scale")
    return resolve_specs(**{key: reward[key] for key in keys if key in reward})


def measured_values(record):
    """Canonical new map, with read compatibility for existing score rows."""
    if "metrics" in record:
        if not isinstance(record["metrics"], dict):
            raise ValueError("Raw metrics must be an object")
        return record["metrics"]
    return {key: record.get(key) for key in ("docking", "qed")}


def checked_measurements(record):
    values = measured_values(record)
    for name, value in values.items():
        if value is not None:
            finite(value, f"Raw metric {name}")
    return values
