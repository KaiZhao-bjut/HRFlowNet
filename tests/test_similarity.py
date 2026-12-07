import unittest
from rdkit import Chem
from molgen.scoring.metrics import MetricMethod
from molgen.scoring.similarity import morgan_tanimoto
from molgen.scoring.specs import metric_spec


class SimilarityTests(unittest.TestCase):
    def test_identity_is_one_and_different_structure_is_lower(self):
        molecule = Chem.MolFromSmiles("CCO")
        self.assertEqual(morgan_tanimoto(molecule, reference_smiles="CCO"), 1.)
        different = morgan_tanimoto(molecule, reference_smiles="c1ccccc1")
        self.assertGreaterEqual(different, 0.)
        self.assertLess(different, 1.)

    def test_explicit_hydrogens_do_not_change_similarity_or_mutate_input(self):
        molecule = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        count = molecule.GetNumAtoms()
        self.assertEqual(morgan_tanimoto(molecule, reference_smiles="CCO"), 1.)
        self.assertEqual(molecule.GetNumAtoms(), count)

    def test_chirality_option_is_explicit(self):
        molecule = Chem.MolFromSmiles("N[C@H](C)C(=O)O")
        reference = "N[C@@H](C)C(=O)O"
        self.assertEqual(morgan_tanimoto(molecule, reference_smiles=reference, use_chirality=False), 1.)
        self.assertLess(morgan_tanimoto(molecule, reference_smiles=reference, use_chirality=True), 1.)

    def test_invalid_reference_and_parameters_are_not_zero_scores(self):
        molecule = Chem.MolFromSmiles("CC")
        for parameters in (dict(reference_smiles=""), dict(reference_smiles="invalid"),
                           dict(reference_smiles="CC", radius=True), dict(reference_smiles="CC", n_bits=0),
                           dict(reference_smiles="CC", use_chirality=1)):
            with self.subTest(parameters=parameters), self.assertRaises(ValueError):
                morgan_tanimoto(molecule, **parameters)

    def test_selected_through_existing_plugin_interface_with_identity(self):
        method = MetricMethod(metric_spec(dict(name="similarity", scorer="molgen.scoring.similarity:morgan_tanimoto",
                                              parameters=dict(reference_smiles="CCO"))))
        self.assertEqual(method(Chem.MolFromSmiles("CCO")), 1.)
        self.assertEqual(method.identity["function"], "molgen.scoring.similarity:morgan_tanimoto")
        self.assertEqual(len(method.identity["source_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
