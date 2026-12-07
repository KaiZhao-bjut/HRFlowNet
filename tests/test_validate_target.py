"""Tests target validation with a mock docking backend."""
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import validate_target as validation


def atom_line(serial, name, xyz, *, residue="LIG", resnum=402, atom_type="C", charge=.1):
    x, y, z = xyz
    return (f"ATOM  {serial:5d} {name:<4s} {residue:>3s} A{resnum:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}{1.:6.2f}{0.:6.2f}    {charge:+6.3f} {atom_type:<2s}\n")


def ligand_text(shift=0., *, smiles=False):
    metadata = "REMARK SMILES CCC\nREMARK SMILES IDX 1 1 2 2 3 3\n" if smiles else ""
    return metadata+"ROOT\n"+"".join(atom_line(i+1, f"C{i+1}", (x+shift, y, 0))
        for i, (x, y) in enumerate(((0, 0), (1.5, 0), (0, 1.5))))+"ENDROOT\nTORSDOF 0\n"


def fake_chemical(*args):
    return SimpleNamespace(evaluate=lambda pairs: None)


class TargetValidationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.ligand = self.root/"ligand.pdbqt"
        self.receptor = self.root/"receptor.pdbqt"
        self.ligand.write_text(ligand_text(), encoding="utf-8")
        self.receptor.write_text(atom_line(1, "CA", (0, 0, 3), residue="ALA", resnum=1), encoding="utf-8")
        self.binary = self.root/"fake_unidock"
        self.binary.write_bytes(b"not an executable; subprocess calls are mocked")

    def args(self, output="run", *extra):
        return ["--receptor", str(self.receptor), "--ligand", str(self.ligand),
                "--output", str(self.root/output), "--reference-is-bound", *extra]

    def execute(self, argv, *, bad_top1=(), returncode=0, broken_mapping=False):
        def backend(command, **kwargs):
            self.assertIsInstance(command, list)
            self.assertNotIn("--score_only", command)
            self.assertNotIn("--local_only", command)
            seed = int(command[command.index("--seed")+1])
            directory = Path(command[command.index("--dir")+1])
            path = directory/"reference_out.pdbqt"
            top = ligand_text(5. if seed in bad_top1 else .5)
            if broken_mapping:
                top = top.replace("C1  ", "XX  ")
            second = ligand_text(.5)
            path.write_text("MODEL 1\nREMARK VINA RESULT: -8.0 0 0\n"+top+"ENDMDL\n"
                            "MODEL 2\nREMARK VINA RESULT: -7.0 0 0\n"+second+"ENDMDL\n", encoding="utf-8")
            index = Path(command[command.index("--ligand_index")+1])
            self.assertEqual(index.read_text(encoding="utf-8").strip(), "../inputs/reference.pdbqt")
            return SimpleNamespace(returncode=returncode)
        with patch.object(validation.shutil, "which", return_value=str(self.binary)), \
             patch.object(validation.subprocess, "run", side_effect=backend), \
             patch.object(validation, "ChemicalReference", side_effect=fake_chemical), \
             redirect_stdout(io.StringIO()):
            return validation.main(argv)

    def test_format_and_automatic_box_source(self):
        pose = validation.read_single(self.ligand, ligand=True)
        self.assertEqual(len(pose.heavy), 3)
        box = validation.make_box(pose)
        self.assertEqual(box["center_source"], "ligand_bounding_box")
        self.assertEqual(box["center"], (.75, .75, 0))
        self.assertEqual(box["size"], (20, 20, 20))
        self.assertEqual(validation.make_box(pose, [1, 2, 3])["center_source"], "explicit")

    def test_multiple_input_models_rejected_without_silently_choosing_one(self):
        self.ligand.write_text("MODEL 1\n"+ligand_text()+"ENDMDL\nMODEL 2\n"+ligand_text()+"ENDMDL\n", encoding="utf-8")
        with self.assertRaises(validation.InputError):
            validation.read_single(self.ligand, ligand=True)

    def test_model_split_preserves_shared_metadata_without_accepting_mixed_atoms(self):
        blocks = validation.model_blocks("REMARK shared\nMODEL 1\nROOT\nENDROOT\nENDMDL\n")
        self.assertTrue(blocks[0].startswith("REMARK shared"))
        with self.assertRaises(validation.InputError):
            validation.model_blocks(ligand_text()+"MODEL 1\n"+ligand_text()+"ENDMDL\n")

    def test_missing_and_unbalanced_torsion_tree_rejected(self):
        for text in (ligand_text().replace("TORSDOF 0", ""),
                     ligand_text().replace("ENDROOT", "BRANCH 1 9\nENDROOT"),
                     ligand_text()+atom_line(4, "C4", (0, 0, 0))):
            with self.subTest(text=text), self.assertRaises(validation.InputError):
                validation.parse_pose(text, ligand=True)

    def test_nonfinite_charge_duplicate_ids_and_misplaced_columns_rejected(self):
        text = ligand_text()
        nonfinite = text.replace("+0.100", "   nan", 1)
        duplicate = text.replace("ATOM      2", "ATOM      1")
        for bad in (nonfinite, duplicate, "ROOT\nATOM bad columns\nENDROOT\nTORSDOF 0\n"):
            with self.assertRaises(validation.InputError):
                validation.parse_pose(bad, ligand=True)

    def test_hydrogens_and_glue_excluded_but_macrocycle_carbon_kept(self):
        text = "ROOT\n"+atom_line(1, "C1", (0, 0, 0), atom_type="CG0")
        text += atom_line(2, "G1", (1, 0, 0), atom_type="G0")
        text += atom_line(3, "H1", (0, 1, 0), atom_type="HD")+"ENDROOT\nTORSDOF 0\n"
        pose = validation.parse_pose(text, ligand=True)
        self.assertEqual([atom.serial for atom in pose.heavy], [1])
        self.assertEqual(pose.heavy[0].element, "C")

    def test_rmsd_does_not_fit_a_translated_ligand_back_to_reference(self):
        left = validation.parse_pose(ligand_text(), ligand=True)
        right = validation.parse_pose(ligand_text(5.), ligand=True)
        pairs, label = validation.atom_correspondence(left, right)
        self.assertEqual(label, "serial_name_type")
        self.assertEqual(validation.rmsd(pairs), 5.)

    def test_atom_order_is_irrelevant_and_untrusted_mapping_is_not_guessed(self):
        left = validation.parse_pose(ligand_text(), ligand=True)
        right = deepcopy(left)
        right.atoms.reverse()
        self.assertEqual(validation.rmsd(validation.atom_correspondence(left, right)[0]), 0.)
        right.atoms = [replace(atom, serial=atom.serial+10) for atom in right.atoms]
        self.assertEqual(validation.atom_correspondence(left, right)[1], "unique_name_type")
        right.atoms = [replace(atom, name="X") for atom in right.atoms]
        with self.assertRaises(validation.InputError):
            validation.atom_correspondence(left, right)

    def test_spatial_hash_detects_duplicate_bound_ligand_in_receptor(self):
        ligand = validation.parse_pose(ligand_text(), ligand=True)
        receptor = validation.parse_pose(atom_line(10, "C", (0, 0, 0), residue="ALA", resnum=1), ligand=False)
        grid = validation.Neighbors(receptor.heavy, 4.)
        self.assertTrue(validation.contacts(ligand, grid, 4., 1.)["severe_clash_pairs_first_20"])

    def test_static_mode_never_launches_backend_or_reports_full_pass(self):
        with patch.object(validation.subprocess, "run") as backend, \
             patch.object(validation, "ChemicalReference") as chemical, redirect_stdout(io.StringIO()):
            code = validation.main(self.args("static", "--static-only"))
        backend.assert_not_called()
        chemical.assert_not_called()
        report = json.loads((self.root/"static/report.json").read_text(encoding="utf-8"))
        self.assertEqual(code, 2)
        self.assertEqual(report["verdict"], "REVIEW")
        self.assertIsNone(report["file_usable_for_unidock"])
        self.assertEqual(report["pose_validation"]["state"], "not_run")

    def test_two_of_three_top1_poses_pass_and_all_records_are_saved(self):
        code = self.execute(self.args(), bad_top1={2})
        report = json.loads((self.root/"run/report.json").read_text(encoding="utf-8"))
        self.assertEqual(code, 0)
        self.assertEqual(report["verdict"], "PASS")
        self.assertEqual(report["pose_validation"]["top1_successes"], 2)
        self.assertEqual(report["pose_validation"]["any_pose_successes"], 3)
        self.assertTrue(report["file_usable_for_unidock"])
        self.assertEqual(len((self.root/"run/poses.csv").read_text(encoding="utf-8").splitlines()), 7)

    def test_all_best_rmsd_poses_passing_does_not_replace_failed_top1(self):
        code = self.execute(self.args(), bad_top1={1, 2, 3})
        report = json.loads((self.root/"run/report.json").read_text(encoding="utf-8"))
        self.assertEqual(code, 2)
        self.assertEqual(report["verdict"], "REVIEW")
        self.assertEqual(report["pose_validation"]["top1_successes"], 0)
        self.assertEqual(report["pose_validation"]["any_pose_successes"], 3)
        self.assertTrue(report["file_usable_for_unidock"])

    def test_reference_provenance_must_be_confirmed_for_pass(self):
        argv = self.args()
        argv.remove("--reference-is-bound")
        self.assertEqual(self.execute(argv), 2)
        report = json.loads((self.root/"run/report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["pose_validation"]["state"], "reference_not_confirmed")

    def test_backend_failure_is_not_a_successful_zero_score(self):
        self.assertEqual(self.execute(self.args(), returncode=7), 1)
        report = json.loads((self.root/"run/report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["verdict"], "FAIL")
        self.assertIsNone(report["file_usable_for_unidock"])
        self.assertTrue(all(run["state"] == "failed" for run in report["redocking"]))

    def test_unknown_output_mapping_requires_review_even_if_other_pose_matches(self):
        self.assertEqual(self.execute(self.args(), broken_mapping=True), 2)
        report = json.loads((self.root/"run/report.json").read_text(encoding="utf-8"))
        self.assertTrue(report["file_usable_for_unidock"])
        self.assertIsNone(report["redocking"][0]["top1_rmsd"])
        self.assertTrue(any(item["code"] == "output_atom_mapping" for item in report["issues"]))

    def test_whitespace_in_output_directory_does_not_break_ligand_index(self):
        self.assertEqual(self.execute(self.args("run with spaces")), 0)

    def test_invalid_input_is_rejected_before_docking_and_original_files_preserved(self):
        original = self.ligand.read_bytes()
        self.receptor.write_text(atom_line(1, "CA", (0, 0, 0), residue="ALA", resnum=1), encoding="utf-8")
        with patch.object(validation.subprocess, "run") as backend, redirect_stdout(io.StringIO()):
            self.assertEqual(validation.main(self.args()), 1)
        backend.assert_not_called()
        report = json.loads((self.root/"run/report.json").read_text(encoding="utf-8"))
        self.assertFalse(report["file_usable_for_unidock"])
        self.assertEqual(self.ligand.read_bytes(), original)

    def test_gpu_index_maps_inside_inherited_visible_devices_without_mutating_parent(self):
        with patch.dict(validation.os.environ, {"CUDA_VISIBLE_DEVICES": "2,5"}):
            environment = validation.gpu_environment("cuda:1")
            self.assertEqual(environment["CUDA_VISIBLE_DEVICES"], "5")
            self.assertEqual(validation.os.environ["CUDA_VISIBLE_DEVICES"], "2,5")
            with self.assertRaises(ValueError):
                validation.gpu_environment("cuda:2")
        with patch.dict(validation.os.environ, {"CUDA_VISIBLE_DEVICES": "-1,0"}), self.assertRaises(ValueError):
            validation.gpu_environment("cuda:0")

    def test_existing_output_is_never_overwritten(self):
        path = self.root/"run"
        path.mkdir()
        marker = path/"keep.txt"
        marker.write_text("keep", encoding="utf-8")
        with redirect_stdout(io.StringIO()), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            validation.main(self.args())
        self.assertEqual(marker.read_text(encoding="utf-8"), "keep")

    def test_optional_symmetry_correction_preserves_receptor_frame(self):
        try:
            import rdkit
        except ImportError:
            self.skipTest("Optional RDKit is unavailable")
        text = "REMARK SMILES CC\nREMARK SMILES IDX 1 1 2 2\nROOT\n"
        text += atom_line(1, "C1", (0, 0, 0))+atom_line(2, "C2", (1.5, 0, 0))+"ENDROOT\nTORSDOF 0\n"
        reference = validation.parse_pose(text, ligand=True)
        report = {"issues": []}
        chemical = validation.ChemicalReference(reference, report, 100)
        self.assertTrue(chemical.available)
        swapped = deepcopy(reference)
        swapped.atoms = [replace(reference.atoms[0], xyz=reference.atoms[1].xyz),
                         replace(reference.atoms[1], xyz=reference.atoms[0].xyz)]
        pairs, _ = validation.atom_correspondence(reference, swapped)
        self.assertEqual(validation.rmsd(pairs), 1.5)
        self.assertEqual(chemical.evaluate(pairs), 0.)
        translated = deepcopy(reference)
        translated.atoms = [replace(atom, xyz=(atom.xyz[0]+5, atom.xyz[1], atom.xyz[2])) for atom in translated.atoms]
        self.assertEqual(chemical.evaluate(validation.atom_correspondence(reference, translated)[0]), 5.)


if __name__ == "__main__":
    unittest.main()
