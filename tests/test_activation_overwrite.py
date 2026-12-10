import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import TensorDataset

from src.fault_injection import run_experiments
from src.fault_injection.activation_overwrite import MODEL_CLASSES


class ActivationOverwriteTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "experiment.json"
        self.output = self.root / "output.csv"
        self.dataset = TensorDataset(torch.zeros(2, 1, 28, 28), torch.zeros(2, dtype=torch.long))
        cpu_only = patch.object(torch.cuda, "is_available", return_value=False)
        cpu_only.start()
        self.addCleanup(cpu_only.stop)

    def configure(self, model_name, layer, value, positions):
        model = MODEL_CLASSES[model_name]()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        checkpoint = self.root / "model.pt"
        torch.save({"model_state_dict": model.state_dict()}, checkpoint)
        config = {
            "model": model_name,
            "checkpoint": str(checkpoint),
            "dataset": "validation",
            "split_seed": 42,
            "injection": {
                "method": "activation_overwrite", "layer": layer,
                "value": value, "positions": positions,
            },
        }
        self.path.write_text(json.dumps(config), encoding="utf-8")

    def run_program(self, *args):
        with contextlib.redirect_stdout(io.StringIO()):
            return run_experiments.main(["--config", str(self.path), *args])

    def read_rows(self):
        with self.output.open(encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))

    def test_check_config_does_not_load_dataset_or_make_csv(self):
        self.configure("cnn", "conv2", 1000, [{"channel": 0, "row": 0, "column": 0}])
        with patch.object(run_experiments, "load_dataset", side_effect=AssertionError("MNIST geladen")):
            self.assertEqual(self.run_program("--check-config"), 0)
        self.assertFalse(self.output.exists())

    def test_late_invalid_position_fails_before_the_dataset_is_loaded(self):
        self.configure("cnn", "conv2", 1000, [
            {"channel": 0, "row": 0, "column": 0},
            {"channel": 0, "row": 14, "column": 0},
        ])
        stderr = io.StringIO()
        with (
            patch.object(run_experiments, "load_dataset", side_effect=AssertionError("MNIST geladen")),
            contextlib.redirect_stderr(stderr),
            self.assertRaises(SystemExit) as failure,
        ):
            self.run_program("--output", str(self.output))
        self.assertEqual(failure.exception.code, 2)
        self.assertIn("Eintrag 2", stderr.getvalue())
        self.assertIn("0 bis 13", stderr.getvalue())
        self.assertFalse(self.output.exists())

    def test_layer_typo_suggests_model_layer(self):
        self.configure("cnn", "con1", 1000, [{"channel": 0, "row": 0, "column": 0}])
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
            self.run_program("--check-config")
        self.assertIn("Meintest du 'conv1'?", stderr.getvalue())

    def test_conv2_two_independent_positions_and_fixed_batch(self):
        # 0.1 deckt auch die Rundung des injizierten Werts in Float32 ab.
        self.configure("cnn", "conv2", 0.1, [
            {"channel": 1, "row": 7, "column": 8},
            {"channel": 2, "row": 0, "column": 13},
        ])
        with patch.object(run_experiments, "load_dataset", return_value=self.dataset):
            self.assertEqual(self.run_program("--output", str(self.output)), 0)
        rows = self.read_rows()
        self.assertEqual([(r["channel"], r["row"], r["column"]) for r in rows], [
            ("1", "7", "8"), ("2", "0", "13"),
        ])
        for row in rows:
            self.assertEqual((row["layer"], row["batch"], row["neuron"]), ("conv2", "0", ""))
            self.assertEqual((row["verified_injections"], row["unchanged_targets"]), ("2", "0"))

    def test_linear_layer_counts_already_equal_value_separately(self):
        self.configure("mlp", "hidden", 0, [{"neuron": 11}])
        with patch.object(run_experiments, "load_dataset", return_value=self.dataset):
            self.assertEqual(self.run_program("--output", str(self.output)), 0)
        [row] = self.read_rows()
        self.assertEqual((row["neuron"], row["channel"], row["batch"]), ("11", "", "0"))
        self.assertEqual((row["verified_injections"], row["unchanged_targets"]), ("0", "2"))

    def test_linear_output_overwrite_changes_predictions(self):
        # Bei gleichen Logits gewinnt Ziffer 0; das Überschreiben lässt Ziffer 9 gewinnen.
        self.configure("mlp", "classifier", 2, [{"neuron": 9}])
        with patch.object(run_experiments, "load_dataset", return_value=self.dataset):
            self.assertEqual(self.run_program("--output", str(self.output)), 0)
        [row] = self.read_rows()
        self.assertEqual(row["changed_predictions"], "2")
        self.assertEqual(float(row["accuracy_without_pct"]), 100.0)
        self.assertEqual(float(row["accuracy_with_pct"]), 0.0)


if __name__ == "__main__":
    unittest.main()
