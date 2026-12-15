"""Pretraining and fine-tuning configs must use the same features and encoder."""

import os
import unittest

import yaml

CFG = os.path.join(os.path.dirname(__file__), "..", "..", "..", "configs")

# Molecule-level properties are not part of flat graphs, so the flat fine-tuning
# config may list them without changing the node and edge features
FLAT_GRAPH_IGNORED = {"chebai_graph.preprocessing.properties.RDKit2DNormalized"}


def _load(path: str) -> dict:
    """Load a YAML file of configs/."""
    with open(os.path.join(CFG, path)) as f:
        return yaml.safe_load(f)


class TestPretrainingConfigs(unittest.TestCase):
    """Unit tests for the consistency of the pretraining configs."""

    PAIRS = [
        # (pretraining data, fine-tuning data, pretraining model, fine-tuning model, ignored)
        (
            "data/pretraining/pubchem_stream_flat.yml",
            "data/chebi50_graph_properties.yml",
            "model/pretraining/gat_multitask_flat.yml",
            "model/baselines/gat.yml",
            FLAT_GRAPH_IGNORED,
        ),
        (
            "data/pretraining/pubchem_stream_augmented.yml",
            "data/augmented/final/chebi50_final_augmented.yml",
            "model/pretraining/gat_multitask_augmented.yml",
            "model/augmented/pooling/amg_pool/gat.yml",
            set(),
        ),
    ]

    def test_same_properties(self) -> None:
        """Test that pretraining and fine-tuning data use the same properties."""
        for pre, fine, _, _, ignored in self.PAIRS:
            pre_props = [
                p for p in _load(pre)["init_args"]["properties"] if p not in ignored
            ]
            fine_props = [
                p for p in _load(fine)["init_args"]["properties"] if p not in ignored
            ]
            self.assertEqual(pre_props, fine_props, msg=f"{pre} vs {fine}")

    def test_same_encoder(self) -> None:
        """Test that pretraining and fine-tuning models use the same encoder."""
        for _, _, pre, fine, _ in self.PAIRS:
            self.assertEqual(
                _load(pre)["init_args"]["config"],
                _load(fine)["init_args"]["config"],
                msg=f"{pre} vs {fine}",
            )

    def test_same_reader_layout(self) -> None:
        """Test that the augmented pretraining data uses the fine-tuning graph layout."""
        pre = _load("data/pretraining/pubchem_stream_augmented.yml")["class_path"]
        fine = _load("data/augmented/final/chebi50_final_augmented.yml")["class_path"]
        self.assertIn("GNWA_FGWA_WFGE", pre)
        self.assertIn("GNWA_FGWA_WFGE", fine)


if __name__ == "__main__":
    unittest.main()
