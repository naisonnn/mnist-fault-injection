import csv
import json
import tempfile
import unittest

from pathlib import Path

from src.analysis.collect_results import collect_results

from src.fault_injection.run_suite import (
    REQUIRED_CSV_FIELDS,
    MANIFEST_VERSION,
    calculate_sha256,
)


class CollectResultsTests(unittest.TestCase):

    def setUp(self):

        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)

        self.root = Path(temp_dir.name)
        self.config_dir = self.root / "experiments"
        self.results_dir = self.root / "results"

        self.relative_path = Path(
            "weight_bitflip/cnn/conv1/upper_exponent/bit_27.json"
        )

        self.config_path = self.config_dir / self.relative_path

        self.result_path = (
            self.results_dir
            / self.relative_path.with_suffix(".csv")
        )

        self.config_path.parent.mkdir(parents=True)
        self.result_path.parent.mkdir(parents=True)

        config = {
            "model": "cnn",
            "checkpoint": "checkpoints/mnist_baseline.pt",
            "dataset": "test",
            "injection": {
                "method": "weight_bitflip",
                "layer": "conv1",
                "bit_index": 27,
                "random_positions": {
                    "seed": 42,
                    "single_trials": 2,
                },
            },
        }

        self.config_path.write_text(
            json.dumps(config),
            encoding="utf-8",
        )

        manifest = {
            "version": MANIFEST_VERSION,
            "limit": 10,
            "configs": {
                self.relative_path.as_posix():
                    calculate_sha256(self.config_path),
            },
            "checkpoints": {},
        }

        manifest_path = self.results_dir / "suite_manifest.json"

        manifest_path.write_text(
            json.dumps(manifest),
            encoding="utf-8",
        )

        self.write_fake_results()

    def write_fake_results(self, samples=10):

        with self.result_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=REQUIRED_CSV_FIELDS,
            )

            writer.writeheader()

            for trial in (1, 2):

                writer.writerow({
                    "model": "cnn",
                    "dataset": "test",
                    "method": "weight_bitflip",
                    "layer": "conv1",
                    "trial_index": trial,
                    "injection_count": 1,
                    "samples": samples,
                    "passed": True,
                    "accuracy_without_pct": 100.0,
                    "accuracy_with_pct": 90.0,
                    "accuracy_loss_pp": 10.0,
                    "duration_seconds": 0.1,
                })

    def test_collect_complete_results(self):

        fields, rows, manifest = collect_results(
            self.config_dir,
            self.results_dir,
        )

        self.assertEqual(len(rows), 2)

        self.assertIn("experiment_family", fields)
        self.assertEqual(rows[0]["experiment_family"], "upper_exponent")
        self.assertEqual(rows[0]["experiment_variant"], "bit_27")
        self.assertEqual(rows[0]["run_type"], "pilot")
        self.assertEqual(rows[0]["suite_limit"], 10)

        self.assertEqual(rows[0]["accuracy_with_pct"], "90.0")

    def test_missing_result_is_rejected(self):

        self.result_path.unlink()

        with self.assertRaises(ValueError):

            collect_results(
                self.config_dir,
                self.results_dir,
            )

    def test_modified_config_is_rejected(self):

        config = json.loads(
            self.config_path.read_text(encoding="utf-8")
        )

        config["injection"]["bit_index"] = 28

        self.config_path.write_text(
            json.dumps(config),
            encoding="utf-8",
        )

        with self.assertRaises(ValueError):

            collect_results(
                self.config_dir,
                self.results_dir,
            )

    def test_incorrect_sample_count_is_rejected(self):

        self.write_fake_results(samples=5)

        with self.assertRaises(ValueError):

            collect_results(
                self.config_dir,
                self.results_dir,
            )