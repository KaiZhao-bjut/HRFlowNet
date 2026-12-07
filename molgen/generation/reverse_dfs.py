"""Legacy chemical reverse-route counting, independent of Torch and policy roles.

The DFS and molecule refinement follow hrflownet_paper_version/building_block_lib.py.
Counts retain RDKit match/template multiplicity; these are NOT hierarchical action
counts. A bounded cache and worker pool belong to one counter/data bundle only.
"""
from collections import OrderedDict, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import multiprocessing
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem


class BuildingBlockLibrary:
    def __init__(self, smiles):
        # Prepared bundles already contain standardized canonical SMILES. Keep the
        # original exact-string membership rule; do not standardize a second time.
        self.smiles = frozenset(smiles)

    def is_block(self, smiles):
        return smiles in self.smiles


class ReverseReaction:
    def __init__(self, template_smarts):
        self.forward_rxn = AllChem.ReactionFromSmarts(template_smarts.strip())
        if self.forward_rxn is None:
            raise ValueError("Invalid reverse-search reaction template")
        self.num_reactants = self.forward_rxn.GetNumReactantTemplates()
        self.reverse_rxn = AllChem.ChemicalReaction()
        for i in range(self.forward_rxn.GetNumProductTemplates()):
            self.reverse_rxn.AddReactantTemplate(self.forward_rxn.GetProductTemplate(i))
        for i in range(self.num_reactants):
            self.reverse_rxn.AddProductTemplate(self.forward_rxn.GetReactantTemplate(i))
        self.reverse_rxn.Initialize()

    def run_reverse(self, product_mol):
        try:
            if not self.reverse_rxn.IsMoleculeReactant(product_mol):
                return None
            candidates = self.reverse_rxn.RunReactants((product_mol,))
        except Exception:
            return None
        valid = []
        for candidate in candidates:
            if len(candidate) != self.num_reactants:
                continue
            reactants = []
            for mol in candidate:
                if mol is None:
                    break
                refined = self._refine_molecule(mol)
                if refined is None:
                    break
                reactants.append(refined)
            if len(reactants) == self.num_reactants:
                valid.append(reactants)
        return valid or None

    @staticmethod
    def _refine_molecule(mol):
        wildcards = [atom.GetIdx() for atom in mol.GetAtoms() if atom.GetSymbol() == "*"]
        if wildcards:
            editable = Chem.RWMol(mol)
            for index in sorted(wildcards, reverse=True):
                editable.ReplaceAtom(index, Chem.Atom("H"))
            try:
                editable.UpdatePropertyCache()
                mol = editable.GetMol()
                if mol is None:
                    return None
            except Exception:
                return None
        smiles = Chem.MolToSmiles(mol).replace("[CH]", "C")
        return Chem.MolFromSmiles(smiles)


class _ReverseSearch:
    def __init__(self, reactions, stock, cache_size):
        self.reactions, self.stock = reactions, stock
        self.cache_size = cache_size
        self._children = OrderedDict()

    def length_dist(self, smiles, remaining):
        if self.stock.is_block(smiles):
            return {0: 1}
        if remaining <= 0:
            return {}
        return self._expand(smiles, remaining)

    def _child_dist(self, smiles, remaining):
        # Both unary and binary callers already tested the child's stock membership.
        if remaining <= 0:
            return {}
        key = (smiles, remaining)
        cached = self._children.get(key)
        if cached is not None:
            self._children.move_to_end(key)
            return cached
        result = self._expand(smiles, remaining)
        if self.cache_size:
            self._children[key] = result
            if len(self._children) > self.cache_size:
                self._children.popitem(last=False)
        return result

    def _expand(self, smiles, remaining):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return {}
        try:
            kekulized = Chem.Mol(mol)
            Chem.Kekulize(kekulized, clearAromaticFlags=True)
        except Exception:
            kekulized = None
        total = defaultdict(int)
        for reaction in self.reactions:
            candidates = reaction.run_reverse(mol)
            if not candidates and kekulized is not None:
                candidates = reaction.run_reverse(kekulized)
            for reactants in candidates or ():
                if len(reactants) == 1:
                    child = Chem.MolToSmiles(reactants[0])
                    if self.stock.is_block(child):
                        total[1] += 1
                        continue
                elif len(reactants) == 2:
                    left, right = map(Chem.MolToSmiles, reactants)
                    left_bb, right_bb = self.stock.is_block(left), self.stock.is_block(right)
                    if not (left_bb or right_bb):
                        continue
                    if left_bb and right_bb:
                        total[1] += 1
                        continue
                    child = right if left_bb else left
                else:
                    continue
                # Each RDKit match contributes, even if its child is cached.
                for length, count in self._child_dist(child, remaining-1).items():
                    total[length+1] += count
        return dict(total)


def dfs_length_dist(mol_smiles, reactions, bb_lib, remaining):
    """Return {reaction depth: enumeration count}, with legacy stopping rules."""
    return _ReverseSearch(reactions, bb_lib, 65536).length_dist(mol_smiles, remaining)


def _load_search(mol_csv, template_txt, cache_size):
    with Path(mol_csv).open(encoding="utf-8", newline="") as stream:
        stock = BuildingBlockLibrary(row["SMILES"] for row in csv.DictReader(stream))
    with Path(template_txt).open(encoding="utf-8") as stream:
        reactions = [ReverseReaction(line.strip()) for line in stream
                     if line.strip() and not line.lstrip().startswith("#")]
    return _ReverseSearch(reactions, stock, cache_size)


_worker_search = None


def _initialize_worker(mol_csv, template_txt, cache_size):
    global _worker_search
    _worker_search = _load_search(mol_csv, template_txt, cache_size)


def _worker_count(task):
    smiles, depth = task
    # Worker/infrastructure exceptions must fail the batch, not masquerade as an
    # empty search. Samples are persisted before this boundary by the sampler.
    return _worker_search.length_dist(smiles, depth)


class ReverseRouteCounter:
    def __init__(self, mol_csv, template_txt, *, workers=1, cache_size=65536):
        if type(workers) is not int or workers < 1:
            raise ValueError("pb_workers must be a positive integer")
        if type(cache_size) is not int or cache_size < 0:
            raise ValueError("pb_cache_size must be a nonnegative integer")
        self.mol_csv, self.template_txt = str(Path(mol_csv).resolve()), str(Path(template_txt).resolve())
        self.workers, self.cache_size = workers, cache_size
        self._search, self._pool = None, None
        self._cache = OrderedDict()
        self._closed = False

    def batch_length_dist(self, smiles, remaining):
        if self._closed:
            raise RuntimeError("Reverse route counter is closed")
        if type(remaining) is not int or remaining < 0:
            raise ValueError("Reverse search depth must be a nonnegative integer")
        unique = list(dict.fromkeys(smiles))
        result, missing = {}, []
        for smi in unique:
            key = (smi, remaining)
            if key in self._cache:
                self._cache.move_to_end(key)
                result[smi] = dict(self._cache[key])
            else:
                missing.append(smi)
        if missing:
            if self.workers == 1:
                if self._search is None:
                    self._search = _load_search(self.mol_csv, self.template_txt, self.cache_size)
                counts = (self._search.length_dist(smi, remaining) for smi in missing)
            else:
                if self._pool is None:
                    self._pool = ProcessPoolExecutor(max_workers=self.workers,
                        mp_context=multiprocessing.get_context("spawn"), initializer=_initialize_worker,
                        initargs=(self.mol_csv, self.template_txt, self.cache_size))
                counts = self._pool.map(_worker_count, ((smi, remaining) for smi in missing))
            for smi, dist in zip(missing, counts):
                result[smi] = dict(dist)
                if self.cache_size:
                    self._cache[(smi, remaining)] = tuple(sorted(dist.items()))
                    while len(self._cache) > self.cache_size:
                        self._cache.popitem(last=False)
        return result

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
        self._search = None
        self._cache.clear()
        self._closed = True
