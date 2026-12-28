import json
import tempfile
import unittest
from pathlib import Path

from src.fault_injection.experiment_config import read_config, resolve_positions

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = PROJECT_ROOT / "experiments" / "conv1_positions.json"


class ExperimentConfigTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "config.json"
        self.config = json.loads(EXAMPLE.read_text(encoding="utf-8"))

    def parse(self):
        self.path.write_text(json.dumps(self.config), encoding="utf-8")
        return read_config(self.path, PROJECT_ROOT)

    def test_existing_sweep_keeps_all_five_positions(self):
        config = read_config(EXAMPLE, PROJECT_ROOT)
        self.assertEqual(config.checkpoint, PROJECT_ROOT / "checkpoints/mnist_baseline.pt")
        self.assertEqual(
            resolve_positions(config.positions, {"channel": 8, "row": 28, "column": 28}, "conv1"),
            [(0, 14, 14), (0, 7, 7), (0, 7, 20), (0, 20, 7), (0, 20, 20)],
        )

    def test_unknown_key_suggests_correct_spelling(self):
        self.config["injection"]["positions"][0]["colum"] = 14
        with self.assertRaisesRegex(ValueError, "Eintrag 1.*colum.*Meintest du 'column'"):
            self.parse()

    def test_batch_is_not_part_of_the_schema(self):
        self.config["injection"]["positions"][0]["batch"] = 0
        with self.assertRaisesRegex(ValueError, "Batch ist fest"):
            self.parse()

    def test_unknown_method_shows_supported_options(self):
        self.config["injection"]["method"] = "weight_bitlfip"

        with self.assertRaisesRegex(
            ValueError, "injection.method.*Meintest du 'weight_bitflip'"
        ):
            self.parse()

    def test_invalid_bit_index_reports_float32_bounds(self):
        self.config["injection"] = {
            "method": "weight_bitflip",
            "layer": "conv1",
            "bit_index": 32,
            "positions": [
                {"out_channel": 0, "in_channel": 0, "kernel_row": 0, "kernel_column": 0}
            ],
        }

        with self.assertRaisesRegex(ValueError, "injection.bit_index.*0 bis 31"):
            self.parse()

    def test_malformed_json_reports_line_and_column(self):
        self.path.write_text('{\n  "model":\n}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Zeile 3, Spalte 1"):
            read_config(self.path, PROJECT_ROOT)

    def test_coordinates_are_checked_against_selected_layer(self):
        config = self.parse()
        with self.assertRaisesRegex(ValueError, "Eintrag 1.*row.*conv2.*0 bis 13"):
            resolve_positions(config.positions, {"channel": 16, "row": 14, "column": 14}, "conv2")

    def test_random_value_mode_accepts_seed(self):
        injection = self.config["injection"]

        injection.pop("value")
        injection.update(value_mode="random", seed=42)

        config = self.parse()

        self.assertEqual(config.value_mode, "random")
        self.assertEqual(config.injection_seed, 42)
        self.assertIsNone(config.value)


    def test_random_value_mode_rejects_invalid_fields(self):
        injection = self.config["injection"]

        injection.pop("value")
        injection["value_mode"] = "random"

        # Fehlender Seed
        with self.assertRaisesRegex(ValueError, "Pflichtfeld fehlt: seed"):
            self.parse()

        # Ungültiger Datentyp
        injection["seed"] = True

        with self.assertRaisesRegex(ValueError, "injection.seed"):
            self.parse()

        # Widersprüchliche Konfiguration
        injection.update(seed=42, value=1000)

        with self.assertRaisesRegex(
            ValueError,
            "injection.value: Unbekanntes Feld",
        ):
            self.parse()


if __name__ == "__main__":
    unittest.main()
