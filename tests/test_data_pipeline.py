"""Synthetic data only; no external datasets or docking executables required."""
import csv
from pathlib import Path
import tempfile
import unittest
import numpy as np

from molgen.data.bundle import load_bundle
from molgen.data.preparation.config import PreparationConfig
from molgen.data.preparation.pipeline import run
from molgen.data.preparation.templates import parse_templates
from molgen.data.preparation.validation import validate_prepared


def build_tiny(root, *, workers=1):
    source = root / "blocks.csv"
    source.write_text("mol_id,SMILES\n001,CCO\n002,CC\n003,C\n", encoding="utf-8")
    template = root / "templates.txt"
    template.write_text("# identity unary reaction\n[C:1]>>[C:1]\n", encoding="utf-8")
    output = root / "bundle"
    run(PreparationConfig(source, template, output, workers=workers, max_cluster_size=10))
    return output


class DataPipelineTests(unittest.TestCase):
    def test_stage_metadata_and_default_clustering_dispatch(self):
        import json
        from molgen.data.preparation.strategies import resolve_method
        from molgen.data.preparation.clusters import split_role
        self.assertIs(resolve_method("bisecting_kmeans"), split_role)
        output = build_tiny(self.root)
        stages = json.loads((output/"stages.json").read_text(encoding="utf-8"))
        self.assertEqual(len(stages), 6)
        self.assertTrue(all(s["state"] == "completed" and s["elapsed_seconds"] >= 0 for s in stages.values()))
        self.assertFalse((output/"work").exists())

    def test_custom_clustering_cannot_publish_missing_role_members(self):
        from unittest.mock import patch
        def omit_rows(rows, features, config, stats):
            yield rows[:1]
        with patch("molgen.data.preparation.strategies.resolve_method", return_value=omit_rows):
            with self.assertRaises(ValueError):
                build_tiny(self.root)
        self.assertFalse((self.root/"bundle").exists())

    def test_data_cli_overrides_limit_with_all_without_running_stages(self):
        import json
        from molgen.data.preparation.cli import parser, configuration
        source, template = self.root/"blocks.csv", self.root/"templates.txt"
        source.write_text("mol_id,SMILES\n1,CC", encoding="utf-8")
        template.write_text("[C:1]>>[C:1]", encoding="utf-8")
        path = self.root/"prepare.json"
        path.write_text(json.dumps(dict(input="blocks.csv", templates="templates.txt", output="bundle", limit=10)), encoding="utf-8")
        config = configuration(parser().parse_args(["--config", str(path), "--limit", "all", "--max-cluster-size", "30"]))
        self.assertIsNone(config.limit)
        self.assertEqual(config.max_cluster_size, 30)
        self.assertEqual(config.input, source)
        self.assertFalse(config.output.exists())

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_unary_only_bundle_reordered_csv_and_hash_guard(self):
        output = build_tiny(self.root)
        manifest, paths = load_bundle(output)
        self.assertEqual(manifest["summary"]["bi_actions"], 0)
        index = output / "molecules/index.csv"
        with index.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(rows[0]["mol_id"], "001")
        with index.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(reversed(rows))
        # Cross-artifact validation uses explicit row IDs; publish hashes detect edits.
        self.assertEqual(validate_prepared(output)["molecules"], 3)
        with self.assertRaises(ValueError):
            load_bundle(output)

    def test_spawn_matches_serial_features(self):
        serial, parallel = self.root / "serial", self.root / "parallel"
        serial.mkdir()
        parallel.mkdir()
        one, two = build_tiny(serial, workers=1), build_tiny(parallel, workers=2)
        for name in ("molecules/features.npy", "clusters/features.npy", "reactions/role_mask.npy"):
            np.testing.assert_array_equal(np.load(one / name), np.load(two / name))
        self.assertEqual((one / "reactions/assignments.csv").read_bytes(), (two / "reactions/assignments.csv").read_bytes())

    def test_identical_roles_keep_both_positions(self):
        source = self.root / "symmetric.txt"
        source.write_text("[C].[C]>>CC\n", encoding="utf-8")
        _, roles, mask = parse_templates(source)
        self.assertEqual(len(roles), 1)
        self.assertEqual(int(mask[0, 0]), 3)

    def test_failed_build_never_publishes(self):
        source = self.root / "bad.csv"
        source.write_text("mol_id,SMILES\n001,C\n001,CC\n", encoding="utf-8")
        template = self.root / "template.txt"
        template.write_text("[C:1]>>[C:1]\n", encoding="utf-8")
        output = self.root / "bundle"
        with self.assertRaises(ValueError):
            run(PreparationConfig(source, template, output, workers=1))
        self.assertFalse(output.exists())
        stages = list(self.root.glob("bundle.building-*"))
        self.assertEqual(len(stages), 1)
        self.assertTrue((stages[0] / "failure.json").is_file())
        self.assertFalse((stages[0] / "manifest.json").exists())

    def test_limited_selection_matches_original_permutation(self):
        from molgen.data.preparation.molecules import prepare_molecules
        source, template = self.root/"input.csv", self.root/"templates.txt"
        source.write_text("mol_id,SMILES\n" + "".join(f"{i},{'C'*(i+1)}\n" for i in range(8)), encoding="utf-8")
        template.write_text("[C:1]>>[C:1]\n", encoding="utf-8")
        output, work = self.root/"selected.csv", self.root/"work"
        work.mkdir()
        config = PreparationConfig(source, template, self.root/"bundle", limit=3, seed=42)
        prepare_molecules(config, {0: "[C:1]"}, output, work)
        with output.open(encoding="utf-8", newline="") as stream:
            actual = [int(r["mol_id"]) for r in csv.DictReader(stream)]
        self.assertEqual(actual, np.random.default_rng(42).permutation(8)[:3].tolist())

    def test_sdf_supplier_smiles_takes_precedence(self):
        from rdkit import Chem
        from molgen.data.preparation.molecules import input_rows
        source = self.root/"input.sdf"
        mol = Chem.MolFromSmiles("CC")
        mol.SetProp("Catalog_ID", "a")
        mol.SetProp("smiles", "CO")
        with Chem.SDWriter(str(source)) as writer:
            writer.write(mol)
        self.assertEqual(list(input_rows(source, "SMILES", "mol_id")), [("a", "CO")])

    def test_multiple_product_and_repeated_templates_are_not_removed(self):
        source = self.root/"multiple.txt"
        source.write_text("[C:1][O:2]>>[C:1].[O:2]\n"*2, encoding="utf-8")
        templates, _, mask = parse_templates(source)
        self.assertEqual(len(templates), 2)
        self.assertEqual(mask.shape[1], 2)

    def test_compact_membership_matches_csv_and_cached_features(self):
        from molgen.data.index import read_index
        from molgen.data.manager import ChemicalDataManager
        output = build_tiny(self.root)
        self.assertFalse((output/"indices/precomputed_indices.pkl").exists())
        self.assertFalse((output/"molecules/filtered.csv").exists())
        index = read_index(output)
        with (output/"clusters/assignments.csv").open(encoding="utf-8", newline="") as stream:
            expected = {}
            for row in csv.DictReader(stream):
                cid = index["role_chunk_to_cluster"][int(row["role_id"]), int(row["chunk_id"])]
                expected.setdefault(cid, []).append(index["mol_lookup"][row["mol_id"]])
        self.assertEqual({cid: list(members) for cid, members in index["cluster_to_mols"].items()}, expected)
        with ChemicalDataManager(output) as dm:
            snapshot = [dm.get_cluster_member(cid, pos) for cid in range(dm.n_clusters)
                        for pos in range(dm.get_cluster_size(cid))]
            _, a = dm.get_cluster_data(0)
            _, b = dm.get_cluster_data(0)
            self.assertEqual(a.data_ptr(), b.data_ptr())
            self.assertLessEqual(dm._cache_bytes, dm._cache_limit)
        with ChemicalDataManager(output, feature_cache_bytes=0) as dm:
            self.assertEqual([dm.get_cluster_member(cid, pos) for cid in range(dm.n_clusters)
                              for pos in range(dm.get_cluster_size(cid))], snapshot)
            dm.get_cluster_data(0)
            self.assertEqual(dm._cache_bytes, 0)

    def test_bundle_requires_explicit_csr_storage_format(self):
        import json
        from molgen.data.bundle import load_bundle
        from molgen.common.io import write_json
        output = build_tiny(self.root)
        manifest = json.loads((output/"manifest.json").read_text(encoding="utf-8"))
        for storage in (None, "pickle-v1"):
            if storage is None:
                manifest.pop("storage_format", None)
            else:
                manifest["storage_format"] = storage
            write_json(output/"manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, "csr-v1"):
                load_bundle(output)

    def test_compact_membership_detects_bad_offsets_and_duplicate_rows(self):
        from molgen.data.index import ClusterMembers, read_index
        from molgen.data.validation import validate_index
        with self.assertRaises(ValueError):
            ClusterMembers(np.array([0,3], dtype=np.int64), np.array([0], dtype=np.int64), ["C"], 1)
        output = build_tiny(self.root)
        index = read_index(output)
        index["cluster_to_mols"] = ClusterMembers(np.array([0,3], dtype=np.int64),
                                                  np.array([0,0,1], dtype=np.int64), ["CCO","CC","C"], 1)
        with self.assertRaises(ValueError):
            validate_index(index, np.load(output/"molecules/features.npy"), np.load(output/"clusters/features.npy"),
                           index["roles"], index["template_smarts"], np.load(output/"reactions/role_mask.npy"))


if __name__ == "__main__":
    unittest.main()
