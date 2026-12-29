import unittest

import pandas as pd

from src.analysis.statistics import (
    build_statistics,
    compare_weight_positions,
    prepare_data,
)


class StatisticsTests(unittest.TestCase):

    def make_row(self, **overrides):

        row = {
            "method": "weight_bitflip",
            "model": "cnn",
            "layer": "conv1",
            "experiment_family": "varying_count",
            "experiment_variant": "repetition_1",
            "config_file": "repetition_1.json",
            "trial_index": 1,
            "samples": 10,
            "accuracy_without_pct": 90.0,
            "accuracy_with_pct": 85.0,
            "accuracy_loss_pp": 5.0,
            "changed_predictions_pct": 20.0,
            "new_errors": 1,
            "invalid_faulty": 1,
            "duration_seconds": 0.1,
            "injection_count": 1,
            "target_capacity": 100,
            "injection_fraction_pct": 1.0,
            "bit_index": 27,
            "injection_seed": None,
            "injected_value": None,
            "positions": "[0]",
            "run_type": "pilot",
            "dataset": "test",
            "passed": True,
        }

        row.update(overrides)

        return row

    def test_accuracy_loss_statistics(self):

        rows = []

        for repetition, loss in enumerate(
            (0.0, 5.0, 10.0),
            start=1,
        ):
            rows.append(
                self.make_row(
                    config_file=f"repetition_{repetition}.json",
                    experiment_variant=f"repetition_{repetition}",
                    accuracy_loss_pp=loss,
                    accuracy_with_pct=90.0 - loss,
                )
            )

        results = build_statistics(pd.DataFrame(rows))
        summary = results["varying_count.csv"].iloc[0]

        self.assertEqual(summary["n_trials"], 3)
        self.assertAlmostEqual(summary["accuracy_loss_pp_mean"], 5.0)
        self.assertAlmostEqual(summary["accuracy_loss_pp_std"], 5.0)
        self.assertEqual(summary["accuracy_loss_pp_min"], 0.0)
        self.assertEqual(summary["accuracy_loss_pp_max"], 10.0)

    def test_additional_percentages(self):

        data = pd.DataFrame([self.make_row()])

        prepared = prepare_data(data)

        self.assertEqual(prepared.iloc[0]["new_errors_pct"], 10.0)
        self.assertEqual(prepared.iloc[0]["invalid_faulty_pct"], 10.0)

    def test_paired_weight_positions(self):

        data = pd.DataFrame([

            self.make_row(
                experiment_family="varying_position",
                experiment_variant="bit_30",
                bit_index=30,
                accuracy_loss_pp=20.0,
            ),

            self.make_row(
                experiment_family="varying_position",
                experiment_variant="random_upper_exponent",
                bit_index=27,
                accuracy_loss_pp=5.0,
            ),
        ])

        paired = compare_weight_positions(data)

        self.assertEqual(len(paired), 1)
        self.assertEqual(paired.iloc[0]["loss_difference_pp"], 15.0)

    def test_missing_position_pair_is_rejected(self):

        data = pd.DataFrame([
            self.make_row(
                experiment_family="varying_position",
                experiment_variant="bit_30",
                bit_index=30,
            ),
        ])

        with self.assertRaises(ValueError):

            compare_weight_positions(data)

    def test_mixed_run_types_are_rejected(self):

        data = pd.DataFrame([

            self.make_row(
                run_type="pilot",
                config_file="pilot.json",
            ),

            self.make_row(
                run_type="final",
                config_file="final.json",
            ),
        ])

        with self.assertRaises(ValueError):

            prepare_data(data)