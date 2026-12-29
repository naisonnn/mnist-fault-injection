import json
import tempfile
import unittest
from pathlib import Path

from src.fault_injection.experiment_config import read_config, resolve_positions, resolve_trials

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = Path(__file__).resolve().parent / "fixtures" / "conv1_positions.json"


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

    def test_position_groups_resolve_to_independent_trials(self):
        injection = self.config["injection"]

        injection.pop("positions")
        injection["layer"] = "pool1"

        injection["position_groups"] = [
            [
                {"channel": 0, "row": 0, "column": 0},
            ],
            [
                {"channel": 0, "row": 0, "column": 0},
                {"channel": 1, "row": 7, "column": 7},
            ],
        ]

        config = self.parse()

        trials = resolve_trials(
            config,
            {"channel": 8, "row": 14, "column": 14},
        )

        self.assertEqual(
            trials,
            [
                ((0, 0, 0),),
                ((0, 0, 0), (1, 7, 7)),
            ],
        )


    def test_position_groups_reject_duplicate_and_invalid_positions(self):
        injection = self.config["injection"]
        injection.pop("positions")

        position = {"channel": 0, "row": 0, "column": 0}

        injection["position_groups"] = [
            [position, position.copy()],
        ]

        axis_sizes = {
            "channel": 8,
            "row": 14,
            "column": 14,
        }

        # Doppelte Position innerhalb desselben Versuchs.
        with self.assertRaisesRegex(ValueError, "Gruppe 1.*Doppelte Position"):
            resolve_trials(self.parse(), axis_sizes)

        # Ungültige Koordinate.
        injection["position_groups"][0][1]["row"] = 14

        with self.assertRaisesRegex(ValueError, "Gruppe 1.*Eintrag 2.*0 bis 13"):
            resolve_trials(self.parse(), axis_sizes)

        # Beide Positionsmodi gleichzeitig sind nicht erlaubt.
        injection["positions"] = [position]

        with self.assertRaisesRegex(ValueError, "Genau eines"):
            self.parse()

    def test_random_single_trials_are_unique_and_reproducible(self):
        injection = self.config["injection"]
        injection.pop("positions")

        injection["random_positions"] = {
            "seed": 42,
            "single_trials": 10,
        }

        config = self.parse()

        axis_sizes = {
            "channel": 2,
            "row": 3,
            "column": 3,
        }

        first = resolve_trials(config, axis_sizes)
        second = resolve_trials(config, axis_sizes)

        self.assertEqual(first, second)
        self.assertEqual(len(first), 10)

        positions = [group[0] for group in first]

        # Alle Positionen müssen unterschiedlich sein.
        self.assertEqual(len(set(positions)), 10)

        # Alle Positionen müssen innerhalb des Tensors liegen.
        for position in positions:
            for index, size in zip(
                position,
                axis_sizes.values(),
            ):
                self.assertTrue(0 <= index < size)

    def test_random_group_sizes_are_nested(self):
        self.config["injection"] = {
            "method": "weight_bitflip",
            "layer": "conv1",
            "bit_index": 29,
            "random_positions": {
                "seed": 123,
                "group_sizes": [1, 3, 7],
            },
        }

        config = self.parse()

        axis_sizes = {
            "out_channel": 8,
            "in_channel": 1,
            "kernel_row": 3,
            "kernel_column": 3,
        }

        trials = resolve_trials(config, axis_sizes)

        self.assertEqual(
            [len(group) for group in trials],
            [1, 3, 7],
        )

        # Die kleineren Gruppen müssen in der größten enthalten sein.
        self.assertEqual(trials[0], trials[2][:1])
        self.assertEqual(trials[1], trials[2][:3])

        # Keine doppelten Positionen innerhalb der größten Gruppe.
        self.assertEqual(len(set(trials[2])), 7)

    def test_random_positions_reject_invalid_requests(self):
        injection = self.config["injection"]
        injection.pop("positions")

        invalid_configs = [
            {"seed": True, "single_trials": 1},
            {"seed": 42, "single_trials": 0},
            {"seed": 42, "group_sizes": [1, 1]},
            {"seed": 42, "group_sizes": [5, 1]},
            {"seed": 42, "group_sizes": [0]},
            {
                "seed": 42,
                "single_trials": 1,
                "group_sizes": [1, 2],
            },
        ]

        for random_config in invalid_configs:
            with self.subTest(random_config=random_config):
                injection["random_positions"] = random_config

                with self.assertRaises(ValueError):
                    self.parse()

        # Mehr Positionen anfordern, als die Schicht besitzt.
        injection["layer"] = "hidden"

        injection["random_positions"] = {
            "seed": 42,
            "single_trials": 13,
        }

        with self.assertRaisesRegex(ValueError, "nur 12"):
            resolve_trials(
                self.parse(),
                {"neuron": 12},
            )

    def test_random_bit_is_reproducible_and_independent_of_positions(self):
        self.config["injection"] = {
            "method": "weight_bitflip",
            "layer": "conv1",
            "random_bit": {
                "seed": 42,
                "min_bit": 27,
                "max_bit": 30,
            },
            "random_positions": {
                "seed": 123,
                "single_trials": 3,
            },
        }

        first = self.parse()
        second = self.parse()

        # Bei gleichem Seed und Intervall entsteht dasselbe Bit.
        self.assertEqual(first.bit_index, 27)
        self.assertEqual(first.bit_index, second.bit_index)

        axis_sizes = {
            "out_channel": 8,
            "in_channel": 1,
            "kernel_row": 3,
            "kernel_column": 3,
        }

        first_trials = resolve_trials(first, axis_sizes)

        # Nur den Bit-Seed verändern.
        self.config["injection"]["random_bit"]["seed"] = 0

        third = self.parse()

        self.assertEqual(third.bit_index, 30)

        # Die Änderung des Bits darf die Positionen nicht beeinflussen.
        self.assertEqual(
            first_trials,
            resolve_trials(third, axis_sizes),
        )

    def test_random_bit_rejects_invalid_requests(self):
        self.config["injection"] = {
            "method": "weight_bitflip",
            "layer": "conv1",
            "positions": [
                {
                    "out_channel": 0,
                    "in_channel": 0,
                    "kernel_row": 0,
                    "kernel_column": 0,
                }
            ],
        }

        invalid_configs = [
            {"seed": True, "min_bit": 27, "max_bit": 30},
            {"seed": 42, "min_bit": -1, "max_bit": 30},
            {"seed": 42, "min_bit": 27, "max_bit": 32},
            {"seed": 42, "min_bit": 30, "max_bit": 27},
            {"seed": 42, "min_bit": 27},
        ]

        for random_config in invalid_configs:
            with self.subTest(random_config=random_config):
                self.config["injection"]["random_bit"] = random_config

                with self.assertRaisesRegex(
                    ValueError,
                    "injection.random_bit",
                ):
                    self.parse()

        # Ein festes und ein zufälliges Bit gleichzeitig sind unzulässig.
        self.config["injection"]["random_bit"] = {
            "seed": 42,
            "min_bit": 27,
            "max_bit": 30,
        }

        self.config["injection"]["bit_index"] = 29

        with self.assertRaisesRegex(ValueError, "Genau eines"):
            self.parse()


if __name__ == "__main__":
    unittest.main()
