import unittest

import numpy as np
from rdkit import Chem

from chebai_graph.preprocessing.properties import (
    AugZeroRDKit2DNormalized,
    ZeroRDKit2DNormalized,
)


class TestZeroRDKit2DNormalized(unittest.TestCase):
    def test_returns_200_zeros_and_sets_encoder_length(self):
        prop = ZeroRDKit2DNormalized(tokens_directory=".")

        values = prop.get_property_value(Chem.MolFromSmiles("CC"))

        self.assertEqual(len(values), 1)
        self.assertEqual(values[0].shape, (200,))
        np.testing.assert_array_equal(values[0], np.zeros(200))
        self.assertEqual(prop.encoder.get_encoding_length(), 200)

    def test_augmented_property_reads_atom_molecule(self):
        prop = AugZeroRDKit2DNormalized(tokens_directory=".")
        augmented_mol = {"nodes": {"atom_nodes": Chem.MolFromSmiles("CC")}}

        values = prop.get_property_value(augmented_mol)

        self.assertEqual(values[0].shape, (200,))
        np.testing.assert_array_equal(values[0], np.zeros(200))
