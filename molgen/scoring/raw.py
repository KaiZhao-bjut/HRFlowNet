"""Independent raw measurements; no weights, beta, lengths or transforms."""
from copy import deepcopy
from dataclasses import dataclass
import math
from rdkit import Chem
from molgen.scoring.metrics import MetricMethod
from molgen.scoring.specs import resolve_specs


@dataclass(frozen=True)
class RawScoreBatch:
    objective_names: tuple
    records: list
    batch_id: str | None


class MolecularScorer:
    """Evaluate selected objectives and independent optional monitor metrics."""

    def __init__(self, *, docking=None, objectives=None, monitor_metrics=()):
        self.objectives, self.monitors = resolve_specs(
            mode="sbdd" if docking is not None else "qed",
            objectives=objectives, monitor_metrics=monitor_metrics)
        self.specs = self.objectives + self.monitors
        self.objective_names = tuple(v.name for v in self.objectives)
        self.metric_names = tuple(v.name for v in self.specs)
        self.required = frozenset(self.objective_names)
        self.docking = docking
        self.docking_metric = next((v for v in self.specs if v.scorer == "docking"), None)
        if (self.docking_metric is not None) != (docking is not None):
            raise ValueError("Provide docking exactly when a selected metric uses it")
        self.methods = {v.name: MetricMethod(v) for v in self.specs if v.scorer != "docking"}

    @property
    def configuration(self):
        return dict(objectives=list(self.objective_names), metrics=[v.to_dict() for v in self.specs],
                    methods=deepcopy({name: method.identity for name, method in self.methods.items()}),
                    docking=self.docking.configuration if self.docking is not None else None)

    @staticmethod
    def _set(row, name, value, status, error=None):
        row["metrics"][name] = value
        row["metric_status"][name] = status
        if error:
            row["metric_errors"][name] = error
        # Compatibility projections; never used to determine objective dimensions.
        if name in {"docking", "qed"}:
            row[name] = value

    def __call__(self, mols, *, batch_id=None):
        records, indices, smiles = [], [], []
        for index, mol in enumerate(mols):
            row = dict(sample_index=index, status="invalid", qed=None, docking=None,
                       metrics={name: None for name in self.metric_names},
                       metric_status={name: "not_evaluated" for name in self.metric_names},
                       metric_errors={}, error=None)
            records.append(row)
            if mol is None:
                continue
            try:
                smi = Chem.MolToSmiles(mol, isomericSmiles=True)
                if not smi:
                    raise ValueError("Empty SMILES")
            except (RuntimeError, ValueError) as error:
                row.update(status="scoring_failed", error=f"{type(error).__name__}: {error}")
                continue
            row["status"] = "scored"
            for name, method in self.methods.items():
                try:
                    self._set(row, name, method(mol), "success")
                except Exception as error:
                    if isinstance(error, MemoryError) or (name in self.required and not isinstance(error, (RuntimeError, ValueError, ArithmeticError))):
                        raise
                    message = f"{type(error).__name__}: {error}"
                    self._set(row, name, None, "failed", message)
                    if name in self.required:
                        row.update(status="scoring_failed", error=f"{name}: {message}")
            # Preserve preset eligibility; failed monitors never block docking.
            if self.docking_metric is not None and row["status"] == "scored":
                indices.append(index)
                smiles.append(smi)
        if self.docking is not None and smiles:
            name = self.docking_metric.name
            try:
                details = self.docking.predict_details(smiles, batch_id=batch_id)
            except Exception as error:
                if name in self.required or isinstance(error, MemoryError):
                    raise
                for index in indices:
                    self._set(records[index], name, None, "failed", f"{type(error).__name__}: {error}")
                return RawScoreBatch(self.objective_names, records, batch_id)
            if len(details) != len(indices):
                raise ValueError("Docking batch size mismatch")
            for index, detail in zip(indices, details):
                row = records[index]
                if detail.score is not None and not math.isfinite(detail.score):
                    if name in self.required:
                        raise FloatingPointError("Nonfinite raw docking score")
                    self._set(row, name, None, "failed", "Nonfinite raw docking score")
                    continue
                self._set(row, name, detail.score, detail.status, detail.error)
                if name in self.required and (detail.status != "success" or detail.score is None):
                    row.update(status="docking_failed", error=detail.error or detail.status)
        return RawScoreBatch(self.objective_names, records, batch_id)
