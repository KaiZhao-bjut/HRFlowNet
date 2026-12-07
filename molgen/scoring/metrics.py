"""Raw single-molecule measurements and the module:function extension seam.

Functions accept an RDKit Mol plus configured keyword parameters and return one
finite scalar. They must not apply weights, beta or reaction-length penalties.
UniDock remains a separate batch backend shared by the selected docking metric.
"""
import hashlib
import importlib
import inspect
import math
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, QED, rdMolDescriptors


def qed_score(molecule):
    value = float(QED.qed(molecule))
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Invalid QED")
    return value


BUILTINS = {
    "qed": qed_score, "mw": Descriptors.MolWt, "logp": Crippen.MolLogP,
    "tpsa": rdMolDescriptors.CalcTPSA, "hbd": Lipinski.NumHDonors,
    "hba": Lipinski.NumHAcceptors, "rotatable_bonds": Lipinski.NumRotatableBonds,
}


class MetricMethod:
    def __init__(self, spec):
        self.spec = spec
        self.arguments = {**spec.parameters, **spec.files}
        if spec.scorer in BUILTINS:
            self.function = BUILTINS[spec.scorer]
            self.identity = {"builtin": spec.scorer}
            if spec.parameters:
                raise ValueError("Built-in descriptors take no configured parameters")
        else:
            module_name, symbol = spec.scorer.split(":")
            self.function = getattr(importlib.import_module(module_name), symbol)
            if not inspect.isfunction(self.function):
                raise ValueError("Custom metric must be a Python function")
            inspect.signature(self.function).bind(object(), **self.arguments)
            path = inspect.getsourcefile(self.function)
            if path is None or not Path(path).is_file():
                raise ValueError("Custom metric needs a source file for checkpoint identity")
            self.identity = {"function": spec.scorer,
                             "source_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}
            self.identity["files"] = {key: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                                      for key, path in spec.files.items()}

    def __call__(self, molecule):
        if self.spec.scorer not in BUILTINS:
            molecule = Chem.Mol(molecule)
        result = self.function(molecule, **self.arguments)
        if isinstance(result, bool):
            raise ValueError("Metric returned a boolean, expected a scalar")
        try:
            value = float(result)
        except (TypeError, ValueError) as error:
            raise ValueError("Metric did not return a numeric scalar") from error
        if not math.isfinite(value):
            raise ValueError("Metric returned NaN/Inf")
        return value
