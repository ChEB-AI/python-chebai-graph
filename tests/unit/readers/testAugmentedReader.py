import unittest

from rdkit import Chem

from chebai_graph.preprocessing.reader import AtomsFGReader_NoFGEdges_NoGraphNode


class TestFGAlkylClassification(unittest.TestCase):
    def classify(self, smiles: str, atom_indices: list[int]) -> str:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            self.fail(f"Could not parse test molecule: {smiles}")

        connected_atoms = [mol.GetAtomWithIdx(index) for index in atom_indices]
        for atom in connected_atoms:
            atom.SetProp("FG", "C")

        reader = AtomsFGReader_NoFGEdges_NoGraphNode()
        fg_nodes = {}
        reader._set_fg_prop(connected_atoms, fg_nodes)
        return fg_nodes[0]["is_alkyl"]

    def test_mapped_saturated_carbon_fragment_is_alkyl(self):
        self.assertEqual(self.classify("[CH3:0][CH2:1][2*]", [0, 1]), "1")

    def test_unsaturated_carbon_fragment_is_not_alkyl(self):
        self.assertEqual(self.classify("C=C", [0, 1]), "0")

    def test_aromatic_carbon_fragment_is_not_alkyl(self):
        self.assertEqual(self.classify("c1ccccc1", list(range(6))), "0")

    def test_heteroatom_fragment_is_not_alkyl(self):
        self.assertEqual(self.classify("CO", [0, 1]), "0")


if __name__ == "__main__":
    unittest.main()
