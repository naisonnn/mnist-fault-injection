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
from src.fault_injection.evaluation import MODEL_CLASSES
from src.fault_injection.weight_bitflip import (
    apply_weight_bitflip,
    apply_weight_bitflip_group,
    prepare_weight_target,
)


class WeightBitflipTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)

        self.root = Path(temp.name)
        self.checkpoint = self.root / "model.pt"
        self.config = self.root / "experiment.json"
        self.output = self.root / "output.csv"

    def configure(self, model_name, layer, bit_index, positions):
        config = {
            "model": model_name,
            "checkpoint": str(self.checkpoint),
            "dataset": "validation",
            "split_seed": 42,
            "injection": {
                "method": "weight_bitflip",
                "layer": layer,
                "bit_index": bit_index,
                "positions": positions,
            },
        }
        self.config.write_text(json.dumps(config), encoding="utf-8")

    def run_program(self, *args):
        with (
            patch.object(torch.cuda, "is_available", return_value=False),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            return run_experiments.main(["--config", str(self.config), *args])

    def test_conv1_positions_flip_only_the_selected_bit_and_do_not_accumulate(self):
        model = MODEL_CLASSES["cnn"]()
        with torch.no_grad():
            model.conv1.weight.fill_(1.0)
        torch.save({"model_state_dict": model.state_dict()}, self.checkpoint)

        target = prepare_weight_target(
            "cnn", self.checkpoint, torch.device("cpu"), "conv1", 29
        )

        for position in ((0, 0, 1, 1), (1, 0, 1, 1)):
            with self.subTest(position=position):
                faulty, before, after, passed = apply_weight_bitflip(target, position)

                self.assertTrue(passed)
                self.assertEqual((before, after), (0x3F800000, 0x1F800000))

                faulty_state = faulty.state_dict()
                reference_state = target.model.state_dict()
                for name, original in model.state_dict().items():
                    original_bits = original.view(torch.int32)
                    expected = original_bits.clone()
                    if name == "conv1.weight":
                        expected[position] = 0x1F800000

                    self.assertTrue(
                        torch.equal(faulty_state[name].view(torch.int32), expected),
                        msg=f"Unerwartete Änderung im Fehlermodell: {name}",
                    )
                    self.assertTrue(
                        torch.equal(reference_state[name].view(torch.int32), original_bits),
                        msg=f"Referenzmodell wurde verändert: {name}",
                    )

    def test_check_config_rejects_late_out_of_bounds_weight_without_mnist(self):
        model = MODEL_CLASSES["cnn"]()
        torch.save({"model_state_dict": model.state_dict()}, self.checkpoint)
        self.configure("cnn", "conv1", 29, [
            {"out_channel": 0, "in_channel": 0, "kernel_row": 0, "kernel_column": 0},
            {"out_channel": 0, "in_channel": 0, "kernel_row": 3, "kernel_column": 0},
        ])

        stderr = io.StringIO()
        with (
            patch.object(
                run_experiments, "load_dataset",
                side_effect=AssertionError("MNIST geladen"),
            ),
            contextlib.redirect_stderr(stderr),
            self.assertRaises(SystemExit) as failure,
        ):
            self.run_program("--check-config")

        self.assertEqual(failure.exception.code, 2)
        self.assertIn("Eintrag 2", stderr.getvalue())
        self.assertIn("kernel_row", stderr.getvalue())
        self.assertIn("0 bis 2", stderr.getvalue())
        self.assertFalse(self.output.exists())

    def test_linear_flip_is_applied_once_and_counts_nonfinite_predictions(self):
        model = MODEL_CLASSES["mlp"]()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.hidden.bias[0] = 1.0
            model.classifier.weight[9, 0] = 1.0

        torch.save({"model_state_dict": model.state_dict()}, self.checkpoint)
        self.configure("mlp", "classifier", 30, [
            {"out_feature": 9, "in_feature": 0}
        ])

        images = torch.zeros(2, 1, 28, 28)
        dataset = TensorDataset(images, torch.tensor([9, 9]))
        with patch.object(run_experiments, "load_dataset", return_value=dataset):
            self.assertEqual(self.run_program("--output", str(self.output)), 0)

        with self.output.open(encoding="utf-8", newline="") as file:
            [row] = list(csv.DictReader(file))

        self.assertEqual(row["samples"], "2")
        self.assertEqual(row["injections_attempted"], "1")
        self.assertEqual(row["verified_injections"], "1")
        self.assertEqual(row["weight_bits_after"], "0x7f800000")
        self.assertEqual(float(row["accuracy_without_pct"]), 100.0)
        self.assertEqual(float(row["accuracy_with_pct"]), 0.0)
        self.assertEqual(row["invalid_faulty"], "2")
        self.assertEqual(row["valid_pairs"], "0")

    def test_weight_group_flips_exact_bits_and_keeps_reference(self):
        model = MODEL_CLASSES["cnn"]()

        with torch.no_grad():
            model.conv1.weight.fill_(1.0)

        torch.save(
            {"model_state_dict": model.state_dict()},
            self.checkpoint,
        )

        # Das höchste Bit testen, um auch den Int32-Sonderfall abzudecken.
        target = prepare_weight_target(
            "cnn",
            self.checkpoint,
            torch.device("cpu"),
            "conv1",
            31,
        )

        groups = [
            ((0, 0, 1, 1), (1, 0, 1, 1)),
            ((2, 0, 1, 1),),
        ]

        for group in groups:
            with self.subTest(group=group):
                faulty, before, after, passed = (
                    apply_weight_bitflip_group(target, group)
                )

                self.assertTrue(passed)

                self.assertEqual(
                    before,
                    [0x3F800000] * len(group),
                )

                self.assertEqual(
                    after,
                    [0xBF800000] * len(group),
                )

                # Sämtliche Parameter des Modells überprüfen.
                for name, reference in model.state_dict().items():
                    expected = reference.view(torch.int32).clone()

                    if name == "conv1.weight":
                        for position in group:
                            expected[position] = (
                                0xBF800000 - (1 << 32)
                            )

                    torch.testing.assert_close(
                        faulty.state_dict()[name].view(torch.int32),
                        expected,
                        atol=0,
                        rtol=0,
                    )

                    # Das Referenzmodell darf sich nicht verändern.
                    torch.testing.assert_close(
                        target.model.state_dict()[name],
                        reference,
                        atol=0,
                        rtol=0,
                    )

    def test_weight_groups_produce_one_csv_row_per_trial(self):
        model = MODEL_CLASSES["mlp"]()

        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()

            model.hidden.weight.fill_(1.0)

        torch.save(
            {"model_state_dict": model.state_dict()},
            self.checkpoint,
        )

        self.configure(
            "mlp",
            "hidden",
            29,
            [{"out_feature": 0, "in_feature": 0}],
        )

        # === Konfiguration auf Positionsgruppen umstellen ===
        config = json.loads(
            self.config.read_text(encoding="utf-8")
        )

        injection = config["injection"]
        injection.pop("positions")

        injection["position_groups"] = [
            [
                {"out_feature": 0, "in_feature": 0},
            ],
            [
                {"out_feature": 0, "in_feature": 0},
                {"out_feature": 1, "in_feature": 0},
            ],
        ]

        self.config.write_text(
            json.dumps(config),
            encoding="utf-8",
        )

        # === Konfiguration ohne MNIST prüfen ===
        with patch.object(run_experiments, "load_dataset") as loader:
            self.assertEqual(
                self.run_program("--check-config"),
                0,
            )

            loader.assert_not_called()

        # === Auswertungsdatensatz erstellen ===
        dataset = TensorDataset(
            torch.zeros(2, 1, 28, 28),
            torch.zeros(2, dtype=torch.long),
        )

        with patch.object(
            run_experiments,
            "load_dataset",
            return_value=dataset,
        ):
            self.assertEqual(
                self.run_program("--output", str(self.output)),
                0,
            )

        # === CSV überprüfen ===
        with self.output.open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))

        self.assertEqual(len(rows), 2)

        self.assertEqual(
            [int(row["injection_count"]) for row in rows],
            [1, 2],
        )

        # Gewichts-Bitflips finden einmal pro Modell statt.
        self.assertEqual(
            [int(row["injections_attempted"]) for row in rows],
            [1, 2],
        )

        self.assertEqual(
            [int(row["verified_injections"]) for row in rows],
            [1, 2],
        )

        self.assertEqual(
            json.loads(rows[1]["weight_bits_before"]),
            ["0x3f800000", "0x3f800000"],
        )

        self.assertEqual(
            json.loads(rows[1]["weight_bits_after"]),
            ["0x1f800000", "0x1f800000"],
        )

    def test_random_bit_and_random_positions_are_recorded(self):
        # === Kontrolliertes Modell erstellen ===
        model = MODEL_CLASSES["mlp"]()

        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()

            model.hidden.weight.fill_(1.0)

        torch.save(
            {"model_state_dict": model.state_dict()},
            self.checkpoint,
        )

        self.configure(
            "mlp",
            "hidden",
            29,
            [{"out_feature": 0, "in_feature": 0}],
        )

        # === Zufällige Positionen und Bitposition konfigurieren ===
        config = json.loads(
            self.config.read_text(encoding="utf-8")
        )

        injection = config["injection"]

        injection.pop("bit_index")
        injection.pop("positions")

        injection["random_bit"] = {
            "seed": 42,
            "min_bit": 27,
            "max_bit": 30,
        }

        injection["random_positions"] = {
            "seed": 123,
            "group_sizes": [1, 2],
        }

        self.config.write_text(
            json.dumps(config),
            encoding="utf-8",
        )

        # === Konfiguration ohne MNIST prüfen ===
        with patch.object(run_experiments, "load_dataset") as loader:
            self.assertEqual(
                self.run_program("--check-config"),
                0,
            )

            loader.assert_not_called()

        # === Experiment ausführen ===
        dataset = TensorDataset(
            torch.zeros(2, 1, 28, 28),
            torch.zeros(2, dtype=torch.long),
        )

        with patch.object(
            run_experiments,
            "load_dataset",
            return_value=dataset,
        ):
            self.assertEqual(
                self.run_program("--output", str(self.output)),
                0,
            )

        # === CSV überprüfen ===
        with self.output.open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))

        self.assertEqual(len(rows), 2)

        for row in rows:
            self.assertEqual(row["bit_mode"], "random")
            self.assertEqual(row["bit_seed"], "42")
            self.assertEqual(row["bit_min"], "27")
            self.assertEqual(row["bit_max"], "30")

            # Beide Versuche verwenden dasselbe zufällig bestimmte Bit.
            self.assertEqual(row["bit_index"], "27")
            self.assertEqual(row["position_seed"], "123")

        self.assertEqual(
            [int(row["verified_injections"]) for row in rows],
            [1, 2],
        )

        # Float32-Wert 1.0:
        # 0x3f800000 XOR (1 << 27) = 0x37800000
        self.assertEqual(
            rows[0]["weight_bits_after"],
            "0x37800000",
        )

        self.assertEqual(
            json.loads(rows[1]["weight_bits_after"]),
            ["0x37800000", "0x37800000"],
        )


if __name__ == "__main__":
    unittest.main()