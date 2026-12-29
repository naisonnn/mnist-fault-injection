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
from src.fault_injection.evaluation import BATCH_SIZE, MODEL_CLASSES, evaluate_predictions

from src.fault_injection.activation_overwrite import (
    CALIBRATION_BATCH_SIZE,
    measure_activation_range,
    sample_activation_value,
    evaluate_activation_group,
    prepare_activation_target,
)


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

    def test_conv2_two_independent_positions_in_every_image(self):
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
            self.assertEqual((row["layer"], row["batch_size"], row["neuron"]), ("conv2", str(BATCH_SIZE), ""))
            self.assertEqual((row["verified_injections"], row["unchanged_targets"]), ("2", "0"))

    def test_linear_layer_counts_already_equal_value_separately(self):
        self.configure("mlp", "hidden", 0, [{"neuron": 11}])
        with patch.object(run_experiments, "load_dataset", return_value=self.dataset):
            self.assertEqual(self.run_program("--output", str(self.output)), 0)
        [row] = self.read_rows()
        self.assertEqual((row["neuron"], row["channel"], row["batch_size"]), ("11", "", str(BATCH_SIZE)))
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

    def test_pool1_overwrite_changes_predictions(self):
        self.configure(
            "cnn",
            "pool1",
            0.5,
            [
                {"channel": 0, "row": 0, "column": 0},
                {"channel": 7, "row": 13, "column": 13},
            ],
        )

        # Gezielten Test-Checkpoint erzeugen, damit eine Veränderung
        # der ersten Aktivierung die Klassifikation beeinflusst.
        checkpoint_path = self.root / "model.pt"
        checkpoint = torch.load(checkpoint_path, weights_only=True)

        state_dict = checkpoint["model_state_dict"]

        state_dict["conv2.weight"][0, 0, 1, 1] = 1.0
        state_dict["classifier.weight"][9, 0] = 1.0

        torch.save(checkpoint, checkpoint_path)

        with patch.object(
            run_experiments,
            "load_dataset",
            return_value=self.dataset,
        ):
            self.assertEqual(
                self.run_program("--output", str(self.output)),
                0,
            )

        rows = self.read_rows()

        # Zwei Positionen entsprechen zwei unabhängigen Versuchen.
        self.assertEqual(len(rows), 2)

        for row in rows:
            self.assertEqual(row["layer"], "pool1")
            self.assertEqual(row["verified_injections"], "2")
            self.assertEqual(row["unchanged_targets"], "0")

        # Erste Position beeinflusst die Vorhersage.
        self.assertEqual(rows[0]["changed_predictions"], "2")

        # Zweite Position beeinflusst die Vorhersage nicht.
        self.assertEqual(rows[1]["changed_predictions"], "0")

    def test_measure_activation_range_across_batches(self):
        model = MODEL_CLASSES["mlp"]()

        # Modell mit kontrollierbaren Aktivierungswerten erzeugen.
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()

            model.hidden.weight[0, 0] = 5.0
            model.hidden.bias[0] = -2.0

        # Mehr als einen Kalibrierungsbatch erzeugen.
        count = CALIBRATION_BATCH_SIZE + 1

        images = torch.zeros(count, 1, 28, 28)
        labels = torch.zeros(count, dtype=torch.long)

        # Erst das letzte Bild erzeugt den maximalen Aktivierungswert.
        images[-1, 0, 0, 0] = 1.0

        dataset = TensorDataset(images, labels)

        min_value, max_value = measure_activation_range(
            model,
            "hidden",
            dataset,
            torch.device("cpu"),
        )

        self.assertEqual(min_value, -2.0)
        self.assertEqual(max_value, 3.0)


    def test_sample_activation_value_is_reproducible(self):
        first = sample_activation_value(-2.0, 3.0, seed=42)
        second = sample_activation_value(-2.0, 3.0, seed=42)

        self.assertEqual(first, second)
        self.assertGreaterEqual(first, -2.0)
        self.assertLessEqual(first, 3.0)

    def test_random_mode_calibrates_once_and_reuses_value(self):
        self.configure(
            "mlp",
            "hidden",
            0,
            [
                {"neuron": 0},
                {"neuron": 1},
            ],
        )

        # === Konfiguration auf zufällige Injektion umstellen ===
        config = json.loads(self.path.read_text(encoding="utf-8"))

        config["injection"].pop("value")
        config["injection"].update(value_mode="random", seed=42)

        self.path.write_text(json.dumps(config), encoding="utf-8")

        # === Modell mit definiertem Aktivierungsintervall vorbereiten ===
        checkpoint_path = self.root / "model.pt"
        checkpoint = torch.load(checkpoint_path, weights_only=True)

        state_dict = checkpoint["model_state_dict"]

        state_dict["hidden.weight"][0, 0] = 5.0
        state_dict["hidden.bias"][0] = -2.0

        torch.save(checkpoint, checkpoint_path)

        # === Konfigurationsprüfung ohne Datensatz ===
        with patch.object(run_experiments, "load_dataset") as loader:
            self.assertEqual(self.run_program("--check-config"), 0)
            loader.assert_not_called()

        # === Unterschiedliche Kalibrierungs- und Auswertungsdaten ===
        images = torch.zeros(2, 1, 28, 28)
        images[1, 0, 0, 0] = 1.0

        labels = torch.zeros(2, dtype=torch.long)

        evaluation_dataset = TensorDataset(images[:1], labels[:1])
        calibration_dataset = TensorDataset(images, labels)

        with patch.object(
            run_experiments,
            "load_dataset",
            side_effect=[evaluation_dataset, calibration_dataset],
        ) as loader:
            self.assertEqual(
                self.run_program(
                    "--limit", "1",
                    "--output", str(self.output),
                ),
                0,
            )

            # Limit gilt nur für die Auswertung.
            self.assertEqual(loader.call_count, 2)

        # === CSV überprüfen ===
        rows = self.read_rows()

        self.assertEqual(len(rows), 2)

        for row in rows:
            self.assertEqual(row["value_mode"], "random")
            self.assertEqual(row["injection_seed"], "42")

            self.assertEqual(float(row["activation_min"]), -2.0)
            self.assertEqual(float(row["activation_max"]), 3.0)

            self.assertAlmostEqual(
                float(row["injected_value"]),
                1.197134,
                places=6,
            )

            self.assertEqual(row["injections_attempted"], "1")

        # Beide Versuche verwenden denselben Injektionswert.
        self.assertEqual(
            rows[0]["injected_value"],
            rows[1]["injected_value"],
        )

    def test_mlp_activation_group_and_independent_trials(self):
        self.configure(
            "mlp",
            "classifier",
            2.0,
            [{"neuron": 9}],
        )

        # Neuron 9 besitzt bereits den vorgesehenen Injektionswert.
        checkpoint_path = self.root / "model.pt"
        checkpoint = torch.load(checkpoint_path, weights_only=True)

        checkpoint["model_state_dict"]["classifier.bias"][9] = 2.0

        torch.save(checkpoint, checkpoint_path)

        target = prepare_activation_target(
            "mlp",
            checkpoint_path,
            torch.device("cpu"),
            "classifier",
            2.0,
        )

        with contextlib.redirect_stdout(io.StringIO()):
            first = evaluate_activation_group(
                target,
                self.dataset,
                [(8,), (9,)],
            )

            second = evaluate_activation_group(
                target,
                self.dataset,
                [(9,)],
            )

        # Zwei Positionen und zwei Bilder.
        self.assertTrue(first["passed"])
        self.assertEqual(first["injections_attempted"], 4)
        self.assertEqual(first["verified_injections"], 2)
        self.assertEqual(first["unchanged_targets"], 2)
        self.assertEqual(first["changed_predictions"], 2)

        # Der zweite Versuch darf den ersten Fehler nicht übernehmen.
        self.assertTrue(second["passed"])
        self.assertEqual(second["injections_attempted"], 2)
        self.assertEqual(second["verified_injections"], 0)
        self.assertEqual(second["unchanged_targets"], 2)
        self.assertEqual(second["changed_predictions"], 0)

    def test_pool1_activation_group(self):
        self.configure(
            "cnn",
            "pool1",
            0.5,
            [{"channel": 0, "row": 0, "column": 0}],
        )

        target = prepare_activation_target(
            "cnn",
            self.root / "model.pt",
            torch.device("cpu"),
            "pool1",
            0.5,
        )

        with contextlib.redirect_stdout(io.StringIO()):
            result = evaluate_activation_group(
                target,
                self.dataset,
                [
                    (0, 0, 0),
                    (7, 13, 13),
                ],
            )

        self.assertTrue(result["passed"])
        self.assertEqual(result["injections_attempted"], 4)
        self.assertEqual(result["verified_injections"], 4)
        self.assertEqual(result["unchanged_targets"], 0)

    def test_position_groups_produce_one_csv_row_per_trial(self):
        self.configure(
            "mlp",
            "hidden",
            0.5,
            [{"neuron": 0}],
        )

        # === Konfiguration auf Positionsgruppen umstellen ===
        config = json.loads(
            self.path.read_text(encoding="utf-8")
        )

        injection = config["injection"]
        injection.pop("positions")

        injection["position_groups"] = [
            [{"neuron": 0}],
            [{"neuron": 0}, {"neuron": 1}],
            [{"neuron": 0}, {"neuron": 1}, {"neuron": 2}],
        ]

        self.path.write_text(
            json.dumps(config),
            encoding="utf-8",
        )

        # Konfigurationsprüfung darf keine MNIST-Daten laden.
        with patch.object(run_experiments, "load_dataset") as loader:
            self.assertEqual(
                self.run_program("--check-config"),
                0,
            )
            loader.assert_not_called()

        # === Experiment ausführen ===
        with patch.object(
            run_experiments,
            "load_dataset",
            return_value=self.dataset,
        ):
            self.assertEqual(
                self.run_program("--output", str(self.output)),
                0,
            )

        rows = self.read_rows()

        # Drei Gruppen ergeben genau drei CSV-Zeilen.
        self.assertEqual(len(rows), 3)

        self.assertEqual(
            [int(row["injection_count"]) for row in rows],
            [1, 2, 3],
        )

        # Der Testdatensatz enthält zwei Bilder.
        self.assertEqual(
            [int(row["injections_attempted"]) for row in rows],
            [2, 4, 6],
        )

        self.assertEqual(
            json.loads(rows[2]["positions"]),
            [
                {"neuron": 0},
                {"neuron": 1},
                {"neuron": 2},
            ],
        )

    def test_random_position_groups_are_written_to_csv(self):
        self.configure(
            "mlp",
            "hidden",
            0.5,
            [{"neuron": 0}],
        )

        config = json.loads(
            self.path.read_text(encoding="utf-8")
        )

        injection = config["injection"]
        injection.pop("positions")

        injection["random_positions"] = {
            "seed": 123,
            "group_sizes": [1, 3, 5],
        }

        self.path.write_text(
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

        # === Versuche ausführen ===
        with patch.object(
            run_experiments,
            "load_dataset",
            return_value=self.dataset,
        ):
            self.assertEqual(
                self.run_program("--output", str(self.output)),
                0,
            )

        rows = self.read_rows()

        self.assertEqual(len(rows), 3)

        self.assertEqual(
            [int(row["injection_count"]) for row in rows],
            [1, 3, 5],
        )

        for row in rows:
            self.assertEqual(row["position_mode"], "random_positions")
            self.assertEqual(row["position_seed"], "123")

        positions = [
            json.loads(row["positions"])
            for row in rows
        ]

        self.assertEqual(positions[0], positions[2][:1])
        self.assertEqual(positions[1], positions[2][:3])

        self.assertEqual(
            [int(row["injections_attempted"]) for row in rows],
            [2, 6, 10],
        )

    def test_results_do_not_depend_on_batch_size(self):
        # Zufällige Gewichte und Bilder; 7 Bilder ergeben auch unvollständige Batches.
        torch.manual_seed(0)
        checkpoint = self.root / "model.pt"
        torch.save({"model_state_dict": MODEL_CLASSES["cnn"]().state_dict()}, checkpoint)
        dataset = TensorDataset(torch.rand(7, 1, 28, 28), torch.arange(7))

        results = []
        for batch_size in (1, 3, 7):
            with (
                patch("src.fault_injection.evaluation.BATCH_SIZE", batch_size),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                target = prepare_activation_target(
                    "cnn", checkpoint, torch.device("cpu"), "conv1", 50.0,
                )
                results.append(evaluate_activation_group(
                    target, dataset, [(0, 5, 5), (3, 14, 14), (7, 27, 27)],
                ))

        self.assertTrue(results[0]["passed"])
        self.assertEqual(results[0]["verified_injections"], 21)
        self.assertGreater(results[0]["changed_predictions"], 0)
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0], results[2])

    def test_nonfinite_output_only_invalidates_its_own_image(self):
        labels = torch.tensor([0, 1, 2, 3])
        dataset = TensorDataset(torch.zeros(4, 1, 28, 28), labels)
        reference = torch.eye(10)[:4]

        faulty = reference.clone()
        faulty[1, 5] = float("nan")     # ungültig
        faulty[2, 7] = float("inf")     # ungültig
        faulty[3, 9] = 2.0              # gültig, aber falsche Ziffer

        with contextlib.redirect_stdout(io.StringIO()):
            result = evaluate_predictions(
                lambda images: reference,
                lambda images: faulty,
                dataset,
                torch.device("cpu"),
            )

        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(result["faulty_accuracy"], 0.25)
        self.assertEqual(result["invalid_reference"], 0)
        self.assertEqual(result["invalid_faulty"], 2)
        self.assertEqual(result["valid_pairs"], 2)
        self.assertEqual(result["changed_predictions"], 1)
        self.assertEqual(result["new_errors"], 3)


if __name__ == "__main__":
    unittest.main()
