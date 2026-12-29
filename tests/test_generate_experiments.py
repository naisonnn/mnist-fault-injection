import unittest

from src.fault_injection.generate_experiments import (
    build_configs,
    calculate_group_sizes,
    count_trials,
)


class GenerateExperimentsTests(unittest.TestCase):

    def test_expected_number_of_configs(self):
        self.assertEqual(len(build_configs()), 96)

    def test_expected_number_of_trials(self):
        configs = build_configs()

        total_trials = sum(
            count_trials(config)
            for config in configs.values()
        )

        self.assertEqual(total_trials, 741)

    def test_expected_number_of_experiment_families(self):
        configs = build_configs()

        families = {path.parent for path in configs}

        self.assertEqual(len(families), 23)

    def test_group_sizes_remove_duplicates(self):

        sizes = calculate_group_sizes(
            72,
            (1, 5, 10, 25, 50, 100),
        )

        self.assertEqual(sizes, [1, 4, 8, 18, 36, 72])

    def test_generation_is_deterministic(self):
        self.assertEqual(build_configs(), build_configs())

    def test_final_experiments_use_test_dataset(self):

        for config in build_configs().values():
            self.assertEqual(config["dataset"], "test")
            self.assertNotIn("split_seed", config)