"""Reverse chemistry/counting regressions; RDKit only, no Torch/GPU required."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from rdkit import Chem
from molgen.generation.reverse_dfs import BuildingBlockLibrary, ReverseReaction, ReverseRouteCounter, dfs_length_dist

BINARY = "[C:1].[O:2]>>[C:1][O:2]"


class ReverseDFSTests(unittest.TestCase):
    def test_real_reverse_templates_preserve_match_multiplicity(self):
        stock = BuildingBlockLibrary(["C", "O"])
        rxn = ReverseReaction(BINARY)
        self.assertEqual(dfs_length_dist("CO", [rxn], stock, 1), {1: 1})
        self.assertEqual(dfs_length_dist("CO", [rxn, rxn], stock, 1), {1: 2})
        symmetric = ReverseReaction("[C:1].[C:2]>>[C:1][C:2]")
        self.assertEqual(dfs_length_dist("CC", [symmetric], stock, 1), {1: 2})

    def test_stock_stops_before_reverse_search_even_at_depth_zero(self):
        rxn = ReverseReaction(BINARY)
        with patch.object(rxn, "run_reverse", side_effect=AssertionError("Must stop at stock")):
            self.assertEqual(dfs_length_dist("CO", [rxn], BuildingBlockLibrary(["CO"]), 0), {0: 1})

    def test_kekule_fallback_preserves_match_count(self):
        rxn = ReverseReaction("[C:1].[C:2]>>[C:1]=[C:2]")
        self.assertIsNone(rxn.run_reverse(Chem.MolFromSmiles("c1ccccc1")))
        stock = BuildingBlockLibrary(["C=CC=CC"])
        self.assertEqual(dfs_length_dist("c1ccccc1", [rxn], stock, 1), {1: 6})

    def test_depth_limit_and_one_stock_branch_rule(self):
        class Routes:
            def run_reverse(self, mol):
                graph = {"CCCO": [("C", "N"), ("CCO", "N"), ("CC", "CO")], "CCO": [("C", "O")]}
                return [[Chem.MolFromSmiles(smi) for smi in pair]
                        for pair in graph.get(Chem.MolToSmiles(mol), [])] or None
        stock = BuildingBlockLibrary(["C", "N", "O"])
        # The two-nonstock CC+CO branch is excluded, even with depth left.
        self.assertEqual(dfs_length_dist("CCCO", [Routes()], stock, 1), {1: 1})
        self.assertEqual(dfs_length_dist("CCCO", [Routes()], stock, 2), {1: 1, 2: 1})
        self.assertEqual(dfs_length_dist("CCCO", [Routes()], stock, 0), {})

    def test_identity_cycle_is_bounded_and_missing_route_is_empty(self):
        rxn = ReverseReaction("[C:1]>>[C:1]")
        self.assertEqual(dfs_length_dist("C", [rxn], BuildingBlockLibrary(["O"]), 3), {})
        self.assertEqual(dfs_length_dist("N", [rxn], BuildingBlockLibrary(["O"]), 3), {})

    def test_repeated_child_and_empty_result_are_cached_without_losing_matches(self):
        def run(cache_size):
            parent_calls = []

            def reverse(reaction, mol):
                smi = Chem.MolToSmiles(mol)
                parent_calls.append(smi)
                branches = {"CCCC": [("CCC", "O"), ("O", "CCC"), ("NCO",), ("NCO",)],
                            "CCCO": [("CCC", "O"), ("NCO",)],
                            "CCC": [("C", "O"), ("O", "C")]}
                return [[Chem.MolFromSmiles(part) for part in split]
                        for split in branches.get(smi, [])] or None

            with tempfile.TemporaryDirectory() as temp, patch.object(ReverseReaction, "run_reverse", reverse):
                root = Path(temp)
                (root/"stock.csv").write_text("mol_id,SMILES\n0,C\n1,O\n", encoding="utf-8")
                (root/"templates.txt").write_text(BINARY+"\n", encoding="utf-8")
                counter = ReverseRouteCounter(root/"stock.csv", root/"templates.txt", cache_size=cache_size)
                try:
                    first = counter.batch_length_dist(["CCCC"], 2)
                    second = counter.batch_length_dist(["CCCO"], 2)
                    # At depth=1 neither non-stock child can undergo another reaction.
                    self.assertEqual(counter.batch_length_dist(["CCCC"], 1), {"CCCC": {}})
                finally:
                    counter.close()
            return first, second, parent_calls

        first, second, uncached = run(0)
        self.assertEqual((first, second), ({"CCCC": {2: 4}}, {"CCCO": {2: 2}}))
        first, second, cached = run(2)
        self.assertEqual((first, second), ({"CCCC": {2: 4}}, {"CCCO": {2: 2}}))
        self.assertEqual((uncached.count("CCC"), cached.count("CCC")), (3, 1))
        # Zero-route states are tried in both aromatic and Kekulé representations.
        self.assertEqual((uncached.count("NCO"), cached.count("NCO")), (6, 2))
        _, _, evicted = run(1)
        self.assertGreater(evicted.count("CCC"), cached.count("CCC"))

    def test_bundle_isolation_cache_copy_and_parallel_equivalence(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/"first.csv").write_text("mol_id,SMILES\n0,C\n1,O\n", encoding="utf-8")
            (root/"second.csv").write_text("mol_id,SMILES\n0,CO\n", encoding="utf-8")
            (root/"templates.txt").write_text(BINARY+"\n"+BINARY+"\n", encoding="utf-8")
            first = ReverseRouteCounter(root/"first.csv", root/"templates.txt", cache_size=2)
            second = ReverseRouteCounter(root/"second.csv", root/"templates.txt", cache_size=2)
            parallel = ReverseRouteCounter(root/"first.csv", root/"templates.txt", workers=2, cache_size=2)
            try:
                query = ["CO", "CO", "N", "C"]
                result = first.batch_length_dist(query, 2)
                self.assertEqual(result["CO"], {1: 2})
                self.assertEqual(second.batch_length_dist(["CO"], 2), {"CO": {0: 1}})
                self.assertEqual(parallel.batch_length_dist(query, 2), result)
                result["C"][0] = 99
                self.assertEqual(first.batch_length_dist(["C"], 2), {"C": {0: 1}})
                self.assertLessEqual(len(first._cache), 2)
                self.assertEqual(first.batch_length_dist(["CO"], 0), {"CO": {}})
            finally:
                for counter in (first, second, parallel):
                    counter.close()
                    counter.close()  # cleanup may be called more than once
            self.assertIsNone(parallel._pool)
            with self.assertRaises(RuntimeError):
                first.batch_length_dist(["CO"], 1)


if __name__ == "__main__":
    unittest.main()
