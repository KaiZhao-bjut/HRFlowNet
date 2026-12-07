"""Mocked backend tests; never launches Uni-Dock."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from rdkit import Chem
from molgen.scoring.docking import RLFastDocking, DockingError


class DockingTests(unittest.TestCase):
    def test_pdbqt_first_pose_center_metadata_and_score_are_independent(self):
        from molgen.scoring.inputs import reference_center, pdbqt_smiles, first_pdbqt_score
        def atom(serial, x, atom_type):
            return f"ATOM  {serial:5d}  C   LIG A   1    {x:8.3f}{0.:8.3f}{0.:8.3f}".ljust(77)+atom_type+"\n"
        path = self.root/"reference.pdbqt"
        path.write_text("MODEL 1\nREMARK SMILES CC\nREMARK SMILES IDX 1 1 2 2\nREMARK VINA RESULT: -3.0 0 0\n"+
            atom(1, 0, "C")+atom(2, 2, "C")+atom(3, 100, "HD")+
            "ENDMDL\nMODEL 2\nREMARK VINA RESULT: -9.0 0 0\n"+atom(1, 999, "C"), encoding="utf-8")
        self.assertEqual(reference_center(path), (1., 0., 0.))
        self.assertEqual(pdbqt_smiles(path), "CC")
        self.assertEqual(first_pdbqt_score(path), -3.)
        path.write_text("MODEL 1\nENDMDL\nMODEL 2\nREMARK VINA RESULT: -9.0 0 0", encoding="utf-8")
        with self.assertRaises(ValueError):
            first_pdbqt_score(path)

    def test_prepared_reference_redocks_without_ligandprep_and_keeps_pose(self):
        self.engine.backend = "direct"
        path, output = self.root/"reference.pdbqt", self.root/"pose.pdbqt"
        path.write_text("ROOT\nENDROOT\nTORSDOF 0\n", encoding="utf-8")
        def backend(command, **kwargs):
            self.assertNotIn("ligandprep", command)
            self.assertEqual(command[command.index("--scoring")+1], "vina")
            self.assertEqual(command[command.index("--refine_step")+1], "3")
            directory = Path(command[command.index("--dir")+1])
            (directory/"reference_out.pdbqt").write_text("MODEL 1\nREMARK VINA RESULT: -7.2 0 0\nENDMDL", encoding="utf-8")
            return SimpleNamespace(returncode=0)
        with patch("molgen.scoring.docking.subprocess.run", side_effect=backend):
            self.assertEqual(self.engine.redock_prepared(path, pose_output=output), -7.2)
        self.assertIn("-7.2", output.read_text(encoding="utf-8"))

    def test_pdbqt_without_smiles_never_fabricates_qed(self):
        from molgen.scoring.reference import score_reference
        path = self.root/"reference.pdbqt"
        path.write_text("ROOT\nENDROOT\n", encoding="utf-8")
        args = SimpleNamespace(receptor=self.root/"protein.pdbqt", ligand=path,
            output=self.root, backend="direct", device="cuda:0", center=[0,0,0], box_size=[22.5]*3,
            search_mode="balance", seed=1, timeout=300, unidocktools="unidocktools",
            unidock="unidock", score_property=None, score_term=None, method="auto", ligand_smiles=None)
        with patch("molgen.scoring.docking.RLFastDocking") as factory:
            engine = factory.return_value.__enter__.return_value
            engine.configuration = {}
            engine.redock_prepared.return_value = -8.
            result = score_reference(args)
            engine.predict_details.assert_not_called()
        self.assertEqual(result["raw_scores"]["docking"], -8.)
        self.assertIsNone(result["raw_scores"]["qed"])
        self.assertEqual(result["raw_scores"]["status"], "docking_only")
        self.assertFalse(result["same_ligand_preparation_as_training"])
        self.assertIsNone(result["accepted_by_training_reward"])

    def test_reference_ligand_roundtrip_does_not_reuse_bound_pose(self):
        from molgen.scoring.reference import load_reference
        molecule = Chem.MolFromSmiles("C[C@H](O)Cl")
        molecule.AddConformer(Chem.Conformer(molecule.GetNumAtoms()))
        with patch("rdkit.Chem.MolFromMol2File", return_value=molecule):
            smiles, scored = load_reference(Path("reference.mol2"))
        self.assertEqual(smiles, Chem.MolToSmiles(molecule, isomericSmiles=True))
        self.assertEqual(scored.GetNumConformers(), 0)
        self.assertEqual(Chem.MolToSmiles(scored, isomericSmiles=True), smiles)

    def test_invalid_reference_ligand_is_not_a_zero_score(self):
        from molgen.scoring.reference import load_reference
        with patch("rdkit.Chem.MolFromMol2File", return_value=None):
            with self.assertRaises(ValueError):
                load_reference(Path("invalid.mol2"))

    def test_reference_uses_training_scorer_and_preserves_positive_raw_score(self):
        from molgen.scoring.reference import score_reference
        from molgen.scoring.docking import DockingResult
        molecule = Chem.MolFromSmiles("CCO")
        args = SimpleNamespace(receptor=self.root/"protein.pdb", ligand=self.root/"ligand.mol2",
            output=self.root, backend="pipeline", device="cuda:1", center=None, box_size=[22.5]*3,
            search_mode="balance", seed=1, timeout=300, unidocktools="unidocktools",
            unidock="unidock", score_property=None, score_term=None)
        with patch("molgen.scoring.reference.load_reference", return_value=("CCO", molecule)), \
                patch("molgen.scoring.docking.RLFastDocking") as factory:
            engine = factory.return_value.__enter__.return_value
            engine.configuration = {"test": True}
            engine.predict_details.return_value = [DockingResult(2.3, "success")]
            result = score_reference(args)
        engine.predict_details.assert_called_once_with(["CCO"], batch_id="reference")
        self.assertEqual(factory.call_args.kwargs["reference_ligand"], str(args.ligand))
        self.assertEqual(factory.call_args.kwargs["num_modes"], 1)
        self.assertEqual(factory.call_args.kwargs["device_id"], 1)
        self.assertIsNone(factory.call_args.kwargs["center"])
        self.assertEqual(result["raw_scores"]["docking"], 2.3)
        self.assertEqual(result["raw_scores"]["status"], "scored")
        self.assertGreater(result["raw_scores"]["qed"], 0)
        self.assertFalse(result["accepted_by_training_reward"])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        protein = self.root / "protein.pdbqt"
        protein.write_text("synthetic placeholder", encoding="utf-8")
        self.engine = RLFastDocking(protein, center=(0, 0, 0), score_property="expected_score", n_workers=1)
        self.addCleanup(self.engine.cleanup)

    def test_reads_named_property_not_first_property(self):
        path = self.root / "pose.sdf"
        molecule = Chem.MolFromSmiles("CC")
        molecule.SetProp("unrelated", "999")
        molecule.SetProp("expected_score", "-7.2")
        with Chem.SDWriter(str(path)) as writer:
            writer.write(molecule)
        self.assertAlmostEqual(self.engine._read_score(path), -7.2)
        self.engine.score_property = "missing"
        with self.assertRaises(ValueError):
            self.engine._read_score(path)

    def test_named_energy_term_and_positive_raw_score(self):
        path = self.root / "pose.sdf"
        molecule = Chem.MolFromSmiles("CC")
        molecule.SetProp("Uni-Dock RESULT", "ENERGY=2.3 LOWER_BOUND=0 UPPER_BOUND=0")
        with Chem.SDWriter(str(path)) as writer:
            writer.write(molecule)
        self.engine.score_property = "Uni-Dock RESULT"
        self.engine.score_term = "ENERGY"
        self.assertAlmostEqual(self.engine._read_score(path), 2.3)

    def test_first_pose_is_preserved_when_later_pose_scores_better(self):
        path = self.root / "multiple_poses.sdf"
        molecule = Chem.MolFromSmiles("CC")
        with Chem.SDWriter(str(path)) as writer:
            for score in ("-3.0", "-9.0"):
                molecule.SetProp("expected_score", score)
                writer.write(molecule)
        self.assertEqual(self.engine._read_score(path), -3.0)

    def test_direct_backend_prepares_only_ligands(self):
        self.engine.backend = "direct"
        self.engine.score_property = "Uni-Dock RESULT"
        self.engine.score_term = "ENERGY"
        receptor_before = self.engine.protein_file.read_bytes()
        commands = []
        def conformer(task):
            index, _, directory = task
            path = directory / f"{index}.sdf"
            path.write_text("synthetic", encoding="utf-8")
            return index, path, None
        def backend(command, **kwargs):
            commands.append(command)
            if "ligandprep" in command:
                self.assertNotIn(str(self.engine.protein_file), command)
                prepared = Path(command[command.index("-sd")+1])
                (prepared/"0.sdf").write_text("synthetic", encoding="utf-8")
            else:
                self.assertEqual(command[command.index("--receptor")+1], str(self.engine.protein_file))
                outputs = Path(command[command.index("--dir")+1])
                molecule = Chem.MolFromSmiles("CC")
                molecule.SetProp("Uni-Dock RESULT", "ENERGY=-8.2 LOWER_BOUND=0")
                with Chem.SDWriter(str(outputs/"0_out.sdf")) as writer:
                    writer.write(molecule)
            return SimpleNamespace(returncode=0)
        with patch.object(self.engine, "_conformer", side_effect=conformer), \
                patch("molgen.scoring.docking.subprocess.run", side_effect=backend):
            details = self.engine.predict_details(["CC"])
        self.assertEqual(len(commands), 2)
        self.assertEqual(details[0].score, -8.2)
        self.assertEqual(self.engine.protein_file.read_bytes(), receptor_before)

    def test_nonzero_exit_is_not_zero_affinity(self):
        def conformer(task):
            index, _, directory = task
            path = directory / f"{index}.sdf"
            path.write_text("placeholder", encoding="utf-8")
            return index, path, None
        with patch.object(self.engine, "_conformer", side_effect=conformer), \
                patch("molgen.scoring.docking.subprocess.run", return_value=SimpleNamespace(returncode=127)):
            with self.assertRaisesRegex(DockingError, "127"):
                self.engine.predict_details(["CC"])

    def test_device_mapping_respects_existing_visibility(self):
        self.engine.device_id = 1
        with patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "3,5"}):
            self.assertEqual(self.engine._device_environment()["CUDA_VISIBLE_DEVICES"], "5")
        with patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "-1"}):
            with self.assertRaises(ValueError):
                self.engine._device_environment()


    def test_one_bad_ligand_does_not_discard_good_scores(self):
        def conformer(task):
            index, _, directory = task
            path = directory / f"{index}.sdf"
            path.write_text("synthetic input", encoding="utf-8")
            return index, path, None
        def backend(command, **kwargs):
            outputs = Path(command[command.index("-sd")+1])
            for index, value in enumerate(("-8.0", "nan")):
                molecule = Chem.MolFromSmiles("CC")
                molecule.SetProp("expected_score", value)
                with Chem.SDWriter(str(outputs/f"{index}.sdf")) as writer:
                    writer.write(molecule)
            return SimpleNamespace(returncode=0)
        with patch.object(self.engine, "_conformer", side_effect=conformer), \
                patch("molgen.scoring.docking.subprocess.run", side_effect=backend):
            details = self.engine.predict_details(["CC", "CCC"], batch_id="synthetic")
        self.assertEqual(details[0].score, -8.)
        self.assertEqual(details[0].status, "success")
        self.assertEqual(details[1].status, "invalid_output")

    def test_all_outputs_missing_field_is_configuration_error(self):
        from molgen.common.backend_logs import BackendLogs
        self.engine._logs = BackendLogs(self.root/"diagnostics")
        def conformer(task):
            index, _, directory = task
            path = directory / f"{index}.sdf"
            path.write_text("synthetic", encoding="utf-8")
            return index, path, None
        def backend(command, **kwargs):
            outputs = Path(command[command.index("-sd")+1])
            with Chem.SDWriter(str(outputs/"0.sdf")) as writer:
                writer.write(Chem.MolFromSmiles("CC"))
            return SimpleNamespace(returncode=0)
        with patch.object(self.engine, "_conformer", side_effect=conformer), \
                patch("molgen.scoring.docking.subprocess.run", side_effect=backend):
            with self.assertRaises(DockingError):
                self.engine.predict_details(["CC"])
        saved = list((self.root/"diagnostics/errors").glob("batch-*-backend.log"))
        self.assertEqual(len(saved), 1)
        self.assertIn("command:", saved[0].read_text(encoding="utf-8"))



if __name__ == "__main__":
    unittest.main()
