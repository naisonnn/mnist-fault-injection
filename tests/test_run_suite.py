import csv
import json
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

from src.fault_injection import run_suite


class RunSuiteTests(unittest.TestCase):

    def setUp(self):

        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)

        self.root = Path(temp_dir.name)
        self.config_dir = self.root / "experiments"
        self.output_dir = self.root / "results"

        self.config_dir.mkdir()

        # Simulierter Checkpoint für die Prüfsummenberechnung.
        checkpoint = self.root / "model.pt"
        checkpoint.write_bytes(b"test-checkpoint")

        config = {
            "model": "cnn",
            "checkpoint": str(checkpoint),
            "dataset": "test",
            "injection": {
                "method": "weight_bitflip",
                "layer": "conv1",
                "bit_index": 27,
                "random_positions": {
                    "seed": 42,
                    "single_trials": 1,
                },
            },
        }

        # Zwei Experimentkonfigurationen erzeugen.
        for name in ("a.json", "b.json"):

            path = self.config_dir / name

            with path.open("w", encoding="utf-8") as file:
                json.dump(config, file)

    def call_suite(self, *args, limit=2):

        return run_suite.main([
            "--config-dir", str(self.config_dir),
            "--output-dir", str(self.output_dir),
            "--limit", str(limit),
            *args,
        ])

    def fake_experiment(
        self,
        config_path,
        output_path=None,
        limit=None,
    ):
        """Simuliert die erfolgreiche Durchführung eines Experiments."""

        if output_path is None:
            return

        with output_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=run_suite.REQUIRED_CSV_FIELDS,
            )

            writer.writeheader()

            writer.writerow({
                "model": "cnn",
                "dataset": "test",
                "method": "weight_bitflip",
                "layer": "conv1",
                "trial_index": 1,
                "injection_count": 1,
                "samples": limit,
                "passed": True,
                "accuracy_without_pct": 100.0,
                "accuracy_with_pct": 50.0,
                "accuracy_loss_pp": 50.0,
                "duration_seconds": 0.1,
            })

    def test_check_config_does_not_create_results(self):

        with patch.object(
            run_suite,
            "run_experiment",
            side_effect=self.fake_experiment,
        ) as mocked:

            self.assertEqual(self.call_suite("--check-config"), 0)

            self.assertEqual(mocked.call_count, 2)

        self.assertFalse(self.output_dir.exists())

    def test_preflight_failure_prevents_execution(self):

        def failing_experiment(config_path, output_path=None, limit=None):

            if config_path.name == "b.json":
                raise ValueError("Ungültige Konfiguration")

            self.fake_experiment(config_path, output_path, limit)

        with patch.object(
            run_suite,
            "run_experiment",
            side_effect=failing_experiment,
        ):
            self.assertEqual(self.call_suite(), 1)

        self.assertFalse(self.output_dir.exists())

    def test_resume_skips_completed_experiments(self):

        def interrupted_experiment(
            config_path,
            output_path=None,
            limit=None,
        ):

            if output_path is not None and config_path.name == "b.json":
                raise ValueError("Simulierter Abbruch")

            self.fake_experiment(config_path, output_path, limit)

        # Erster Lauf: Experiment A erfolgreich, Experiment B abgebrochen.
        with patch.object(
            run_suite,
            "run_experiment",
            side_effect=interrupted_experiment,
        ):
            self.assertEqual(self.call_suite(), 1)

        self.assertTrue((self.output_dir / "a.csv").exists())
        self.assertFalse((self.output_dir / "b.csv").exists())

        # Zweiter Lauf: Nur das fehlende Experiment ausführen.
        with patch.object(
            run_suite,
            "run_experiment",
            side_effect=self.fake_experiment,
        ) as mocked:

            self.assertEqual(self.call_suite("--resume"), 0)

            executed = [
                call.args[0].name
                for call in mocked.call_args_list
                if call.kwargs.get("output_path") is not None
            ]

            self.assertEqual(executed, ["b.json"])

        self.assertTrue((self.output_dir / "b.csv").exists())

    def test_resume_rejects_different_limit(self):

        with patch.object(
            run_suite,
            "run_experiment",
            side_effect=self.fake_experiment,
        ):
            self.assertEqual(self.call_suite(), 0)
            self.assertEqual(self.call_suite("--resume", limit=3), 1)

    def test_resume_rejects_incomplete_csv(self):

        with patch.object(
            run_suite,
            "run_experiment",
            side_effect=self.fake_experiment,
        ):
            self.assertEqual(self.call_suite(), 0)

            # Eine vorhandene Ergebnisdatei absichtlich beschädigen.
            (self.output_dir / "a.csv").write_text(
                "model,dataset\ncnn,test\n",
                encoding="utf-8",
            )

            self.assertEqual(self.call_suite("--resume"), 1)