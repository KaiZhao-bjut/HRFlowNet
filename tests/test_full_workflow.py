"""Uses fake training subprocesses."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from molgen.common.io import write_json
from scripts.train_adrb2_full import make_plan, read_plan, execute


class FullWorkflowTests(unittest.TestCase):
    def test_smoke_cli_accepts_published_dataset_without_bb_input(self):
        from scripts.test_training import arguments
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            dataset = root / "dataset"
            dataset.mkdir()
            (dataset / "manifest.json").write_text("{}", encoding="utf-8")
            command = ["test_training.py", "--data-root", str(dataset), "--backend", "qed",
                       "--device", "cpu", "--output", str(root / "new_test")]
            with patch("sys.argv", command):
                args = arguments()
            self.assertIsNone(args.input)
            self.assertEqual(args.data_root, dataset)
            self.assertFalse(args.output.exists())

    def test_smoke_cli_rejects_missing_manifest_and_ambiguous_data_source(self):
        from scripts.test_training import arguments
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            base = ["test_training.py", "--data-root", str(root), "--backend", "qed",
                    "--device", "cpu", "--output", str(root / "new_test")]
            for command in (base, base + ["--input", str(root / "blocks.sdf")]):
                with self.subTest(command=command), patch("sys.argv", command), redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as error:
                        arguments()
                    self.assertEqual(error.exception.code, 2)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.source = self.root/"blocks.sdf"
        self.source.write_text("test input; never parsed by these orchestration tests", encoding="utf-8")
        receptor = self.root/"receptor.pdb"
        receptor.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\nEND\n")
        ligand = self.root/"ligand.mol2"
        ligand.write_text("@<TRIPOS>MOLECULE\nmono\n1 0 0 0 0\nSMALL\nNO_CHARGES\n"
                          "@<TRIPOS>ATOM\n1 C1 0.0 0.0 0.0 C.3\n@<TRIPOS>BOND\n")
        self.output = self.root/"experiment"
        self.args = argparse.Namespace(input=self.source, output=self.output, templates=None,
            receptor=receptor, reference_ligand=ligand, workers=None, docking_workers=None,
            seed=None, step_decay=None, device="cuda:1")

    def test_full_data_and_selected_old_training_recipe(self):
        plan = make_plan(self.args)
        self.assertIsNone(plan["prepare"]["limit"])
        self.assertEqual(plan["prepare"]["max_cluster_size"], 1500)
        self.assertEqual(plan["prepare"]["seed"], 42)
        self.assertFalse(plan["prepare"]["deduplicate_smiles"])
        self.assertEqual(plan["train"]["reward"]["step_decay"], 0.6)
        self.assertEqual(plan["train"]["training"]["iterations"], 1000)
        self.assertEqual(plan["train"]["training"]["batch_size"], 64)
        self.assertEqual(plan["train"]["model"]["pb_mode"], "none")
        self.assertEqual(plan["train"]["docking"]["backend"], "pipeline")
        self.assertEqual(plan["train"]["docking"]["receptor"], str(self.args.receptor))
        self.assertEqual(plan["train"]["docking"]["reference_ligand"], str(self.args.reference_ligand))
        self.assertEqual(plan["train"]["docking"]["n_workers"], 8)
        self.assertFalse(self.output.exists())

    def test_resume_rejects_modified_scientific_plan(self):
        plan = make_plan(self.args)
        self.output.mkdir()
        write_json(self.output/"plan.json", plan)
        self.assertEqual(read_plan(self.output), plan)
        plan["train"]["reward"]["step_decay"] = 1.0
        write_json(self.output/"plan.json", plan)
        with self.assertRaisesRegex(ValueError, "Saved plan changed"):
            read_plan(self.output)

    def test_prepare_failure_never_launches_training(self):
        plan = make_plan(self.args)
        self.output.mkdir()
        def run_stage(name, *args):
            if name == "02_prepare_data":
                raise RuntimeError("synthetic preparation failure")
        with patch("scripts.train_adrb2_full.shutil.which", return_value="/bin/mock"), \
                patch("scripts.train_adrb2_full.run_stage", side_effect=run_stage) as stage, \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(execute(plan, self.output, resume=False), 1)
        self.assertEqual([c.args[0] for c in stage.call_args_list], ["01_environment", "02_prepare_data"])

    def test_resume_reuses_bundle_and_invokes_checkpoint_restore(self):
        plan = make_plan(self.args)
        (self.output/"dataset").mkdir(parents=True)
        run = self.output/"run"
        run.mkdir()
        write_json(run/"resolved.json", plan["train"])
        write_json(run/"status.json", dict(state="completed", completed_iteration=999,
                                         csv_export=dict(error=None), export_directory="snapshot"))
        (run/"results").mkdir()
        write_json(run/"results/latest_export.json", dict(directory="exports/snapshot"))
        manifest = dict(config=plan["prepare"], summary=dict(molecules=200000), source_sha256={})
        with patch("scripts.train_adrb2_full.shutil.which", return_value="/bin/mock"), \
                patch("scripts.train_adrb2_full.load_bundle", return_value=(manifest, {})), \
                patch("scripts.train_adrb2_full.checkpoint_reference", return_value=(run/"checkpoint.pt", dict(iteration=999))), \
                patch("scripts.train_adrb2_full.training_counts", return_value=dict(trained_samples=64000)), \
                patch("scripts.train_adrb2_full.run_stage") as stage, redirect_stdout(io.StringIO()):
            self.assertEqual(execute(plan, self.output, resume=True), 0)
        self.assertEqual([c.args[0] for c in stage.call_args_list], ["01_environment", "03_train"])
        self.assertIn("--resume", stage.call_args.args[1])


if __name__ == "__main__":
    unittest.main()
