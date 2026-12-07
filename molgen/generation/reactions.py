"""Original RDKit enumeration-order selection with structured diagnostics."""
from dataclasses import dataclass, asdict
from rdkit import Chem


@dataclass(frozen=True)
class ReactionConfig:
    max_products: int = 2

    def __post_init__(self):
        if type(self.max_products) is not int or self.max_products < 1:
            raise ValueError("max_products 必须为正整数")

    def to_dict(self): return asdict(self)


@dataclass(frozen=True)
class ReactionResult:
    molecule: object | None
    status: str
    error: str | None = None
    candidate_smiles: tuple[str, ...] = ()


def refine_product(mol):
    atoms_to_remove = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "*"]
    if atoms_to_remove:
        rw = Chem.RWMol(mol)
        for idx in sorted(atoms_to_remove, reverse=True):
            rw.ReplaceAtom(idx, Chem.Atom("H"))
        try:
            rw.UpdatePropertyCache()
            mol = rw.GetMol()
        except Exception:
            return None
    try:
        Chem.SanitizeMol(mol)
        mol = Chem.RemoveHs(mol)
        smi = Chem.MolToSmiles(mol)
        if "[CH]" in smi:
            smi = smi.replace("[CH]", "C")
        return Chem.MolFromSmiles(smi)
    except (Chem.rdchem.KekulizeException, Chem.rdchem.AtomValenceException):
        return None


def execute_reaction(reaction, reactants, config=None):
    config = config or ReactionConfig()
    if len(reactants) != reaction.GetNumReactantTemplates() or any(m is None for m in reactants):
        return ReactionResult(None, "invalid_reactants")
    try:
        products = reaction.RunReactants(tuple(reactants), config.max_products)
        if not products:
            return ReactionResult(None, "no_product")
        # Preserve enumeration order: only the first group's first product is
        # selected, even if a later candidate could be sanitized successfully.
        mol = refine_product(products[0][0]) if products[0] else None
        if mol is not None:
            return ReactionResult(mol, "success", candidate_smiles=(Chem.MolToSmiles(mol),))
        return ReactionResult(None, "invalid_product", "所选产物无法按原版规则清理")
    except Exception as error:
        # Preserve the original per-reaction failure boundary and retain its cause.
        return ReactionResult(None, "chemistry_error", f"{type(error).__name__}: {error}")
