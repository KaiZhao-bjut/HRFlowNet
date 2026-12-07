"""Terminal backward correction: none or the legacy uniform reverse-DFS count."""
import math
from typing import Protocol
import torch

class BackwardProbability(Protocol):
    mode: str
    def log_prob(self, trajectory, *, device) -> torch.Tensor:
        """Return one finite log probability per complete trajectory."""
        ...

    def close(self):
        """Release any reverse-search workers and cache."""
        ...

class NoBackwardCorrection:
    mode = "none"
    def log_prob(self, trajectory, *, device):
        return torch.zeros(len(trajectory["final_mols"]), dtype=torch.float32, device=device)

    def close(self):
        pass


class UniformBackwardCorrection:
    mode = "uniform"

    def __init__(self, data_manager, max_reaction_steps, *, workers=1, cache_size=65536):
        from molgen.generation.reverse_dfs import ReverseRouteCounter
        if type(max_reaction_steps) is not int or max_reaction_steps < 0:
            raise ValueError("uniform PB requires a nonnegative max_reaction_steps")
        self.max_reaction_steps = max_reaction_steps
        self.counter = ReverseRouteCounter(data_manager.paths["mol_csv"], data_manager.paths["template_txt"],
                                           workers=workers, cache_size=cache_size)

    def log_prob(self, trajectory, *, device):
        from rdkit import Chem
        smiles = []
        for mol in trajectory["final_mols"]:
            try:
                smiles.append(Chem.MolToSmiles(mol) if mol is not None else None)
            except Exception:
                smiles.append(None)
        distributions = self.counter.batch_length_dist((smi for smi in smiles if smi is not None),
                                                       self.max_reaction_steps)
        values = []
        for smi in smiles:
            count = sum(distributions.get(smi, {}).values())
            # Preserve legacy fallback: no enumerated route => zero correction.
            values.append(-math.log(count) if count > 0 else 0.0)
        return torch.tensor(values, dtype=torch.float32, device=device)

    def close(self):
        self.counter.close()


def make_backward_probability(mode="none", *, data_manager=None, max_reaction_steps=None,
                              workers=1, cache_size=65536):
    if mode == "none":
        return NoBackwardCorrection()
    if mode == "uniform":
        if data_manager is None:
            raise ValueError("uniform PB requires the model's validated data manager")
        return UniformBackwardCorrection(data_manager, max_reaction_steps, workers=workers, cache_size=cache_size)
    raise ValueError("Supported pb_mode values are none and uniform")
