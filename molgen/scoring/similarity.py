"""Optional raw Morgan/Tanimoto metric, selected via module:function only.

No weights, docking, reward transforms or training state belong here.
The reference SMILES and fingerprint options are explicit scoring parameters.
"""
from functools import lru_cache
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator


@lru_cache(maxsize=128)
def _reference(reference_smiles, radius, n_bits, use_chirality):
    molecule = Chem.MolFromSmiles(reference_smiles)
    if molecule is None or not molecule.GetNumAtoms():
        raise ValueError("Similarity reference must be a valid nonempty SMILES")
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=radius, fpSize=n_bits, includeChirality=use_chirality)
    return generator, generator.GetFingerprint(Chem.RemoveHs(molecule))


def morgan_tanimoto(molecule, *, reference_smiles, radius=2, n_bits=2048, use_chirality=False):
    """Return raw similarity in [0,1]; never infer a reference from the pocket ligand."""
    if not isinstance(reference_smiles, str) or not reference_smiles.strip():
        raise ValueError("reference_smiles must be explicitly provided")
    if type(radius) is not int or radius < 0 or type(n_bits) is not int or n_bits < 1:
        raise ValueError("radius must be a nonnegative integer; n_bits a positive integer")
    if type(use_chirality) is not bool:
        raise ValueError("use_chirality must be boolean")
    if molecule is None or not molecule.GetNumAtoms():
        raise ValueError("Cannot measure similarity of an empty molecule")
    generator, reference = _reference(reference_smiles, radius, n_bits, use_chirality)
    fingerprint = generator.GetFingerprint(Chem.RemoveHs(molecule))
    return float(DataStructs.TanimotoSimilarity(fingerprint, reference))
