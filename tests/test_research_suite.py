"""CPU fixtures for the released ablation and figure interfaces."""
import json
from pathlib import Path
import unittest

import numpy as np
import torch

from ablations.component_a_series import run_component_ablation as components
from ablations.mapping import MODEL_SPECS


class ResearchSuiteTests(unittest.TestCase):
    def test_display_mapping(self):
        self.assertEqual(list(MODEL_SPECS), [f"F{i}" for i in range(1, 10)])
        self.assertEqual([setting[0] for setting in MODEL_SPECS.values()],
                         ["F1", "F2", "F3", "F5", "A1", "A2", "A3", "A4", "F4"])

    def test_component_models_construct(self):
        torch.set_num_threads(2)
        base = json.loads((components.ROOT / "archived_F4_config.json").read_bytes())["model_config"]
        packed = [{"X": np.zeros((1, 60, width), dtype=np.float32),
                   "y_reg": np.zeros((1, 60, 17), dtype=np.float32)}
                  for width in components.c.WIDTHS]
        for variant in components.VARIANTS:
            with self.subTest(variant=variant):
                model, config = components.build(base, variant, {"train": packed}, 3043, torch.device("cpu"))
                self.assertEqual(len(model.session_adapters), 1 if variant == "A3" else 4)
                self.assertEqual(model.mode_embedding is None, variant == "A1")
                self.assertEqual(model.use_mode_gated_experts, variant != "A2")
                self.assertEqual(model.direction_head is None, variant == "A4")
                self.assertEqual(config["lambda_direction"], 0 if variant == "A4" else .02)

    def test_figure_notebook_clean_and_compiles(self):
        path = Path(__file__).resolve().parents[1] / "notebooks/DYNAMO_paper_figures.ipynb"
        notebook = json.loads(path.read_bytes())
        for i, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] == "code":
                self.assertEqual(cell["outputs"], [])
                self.assertIsNone(cell["execution_count"])
                compile("".join(cell["source"]), f"{path.name}:{i}", "exec")
