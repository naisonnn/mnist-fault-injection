"""Generiert die JSON-Konfigurationen der finalen Experimente."""

import argparse
import json
from pathlib import Path


# ===== ALLGEMEINE KONFIGURATION =====

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "experiments" / "final"

CHECKPOINTS = {
    "cnn": "checkpoints/mnist_baseline.pt",
    "mlp": "checkpoints/mnist_mlp_baseline.pt",
}

DATASET = "test"


# ===== SEEDS =====

POSITION_SEED = 42

# Seeds für unabhängige Wiederholungen
POSITION_SEEDS = (123, 124, 125)
VALUE_SEEDS = (42, 43, 44)

BIT_SEED = 42


# ===== GEWICHTS-BITFLIP =====

# Modell, Schichtname, Anzahl der Gewichte
WEIGHT_TARGETS = (
    ("cnn", "conv1", 8 * 1 * 3 * 3),
    ("cnn", "classifier", 10 * 784),
    ("mlp", "hidden", 12 * 784),
)

# Zu untersuchende Float32-Bitbereiche
BIT_RANGES = {
    "upper_exponent": range(27, 31),
    "lower_exponent": range(23, 27),
    "upper_mantissa": range(12, 23),
}

BIT_SWEEP_POSITIONS = 5
WEIGHT_POSITION_TRIALS = 20

WEIGHT_PERCENTAGES = (1, 5, 10, 25, 50, 100)


# ===== AKTIVIERUNGSINJEKTION =====

# Modell, Schichtname, Anzahl der Aktivierungswerte
ACTIVATION_TARGETS = (
    ("cnn", "conv1", 8 * 28 * 28),
    ("cnn", "conv2", 16 * 14 * 14),
    ("cnn", "pool1", 8 * 14 * 14),
    ("mlp", "hidden", 12),
)

ACTIVATION_POSITION_TRIALS = 20

CNN_ACTIVATION_PERCENTAGES = (1, 5, 10, 25)
MLP_ACTIVATION_PERCENTAGES = (1, 5, 10, 25, 50, 100)


# ===== HILFSFUNKTIONEN =====

def calculate_group_sizes(capacity, percentages):
    """Ermittelt die Injektionsanzahlen anhand prozentualer Anteile."""

    sizes = {1}

    for percentage in percentages:
        # Ganzzahlige Berechnung mit Aufrundung
        count = (capacity * percentage + 99) // 100
        sizes.add(count)

    return sorted(sizes)


def random_upper_exponent():
    """Konfiguration eines zufällig gewählten höheren Exponentenbits."""

    return {
        "seed": BIT_SEED,
        "min_bit": 27,
        "max_bit": 30,
    }


def add_config(
    configs,
    model,
    layer,
    method,
    family,
    filename,
    **injection_options,
):
    """Erstellt eine Experimentkonfiguration mit relativem Dateipfad."""

    relative_path = (
        Path(method)
        / model
        / layer
        / family
        / f"{filename}.json"
    )

    if relative_path in configs:
        raise ValueError(f"Doppelte Konfiguration: {relative_path}")

    configs[relative_path] = {
        "model": model,
        "checkpoint": CHECKPOINTS[model],
        "dataset": DATASET,
        "injection": {
            "method": method,
            "layer": layer,
            **injection_options,
        },
    }


# ===== GEWICHTS-BITFLIP-EXPERIMENTE =====

def generate_weight_configs(configs):

    for model, layer, capacity in WEIGHT_TARGETS:

        # === Feste Positionen, variierende Bits ===

        for family, bits in BIT_RANGES.items():
            for bit in bits:

                add_config(
                    configs,
                    model,
                    layer,
                    "weight_bitflip",
                    family,
                    f"bit_{bit:02d}",
                    bit_index=bit,
                    random_positions={
                        "seed": POSITION_SEED,
                        "single_trials": BIT_SWEEP_POSITIONS,
                    },
                )

        # === Variierende Positionen, festes Bit 30 ===

        add_config(
            configs,
            model,
            layer,
            "weight_bitflip",
            "varying_position",
            "bit_30",
            bit_index=30,
            random_positions={
                "seed": POSITION_SEED,
                "single_trials": WEIGHT_POSITION_TRIALS,
            },
        )

        # === Variierende Positionen, zufälliges Exponentenbit ===

        add_config(
            configs,
            model,
            layer,
            "weight_bitflip",
            "varying_position",
            "random_upper_exponent",
            random_bit=random_upper_exponent(),
            random_positions={
                "seed": POSITION_SEED,
                "single_trials": WEIGHT_POSITION_TRIALS,
            },
        )

        # === Variierende Injektionsanzahl ===

        group_sizes = calculate_group_sizes(
            capacity,
            WEIGHT_PERCENTAGES,
        )

        for repetition, seed in enumerate(POSITION_SEEDS, start=1):

            add_config(
                configs,
                model,
                layer,
                "weight_bitflip",
                "varying_count",
                f"repetition_{repetition}",
                random_bit=random_upper_exponent(),
                random_positions={
                    "seed": seed,
                    "group_sizes": group_sizes,
                },
            )


# ===== AKTIVIERUNGSINJEKTIONS-EXPERIMENTE =====

def generate_activation_configs(configs):

    for model, layer, capacity in ACTIVATION_TARGETS:

        # === Variierende Positionen ===

        # Beim MLP stehen nur 12 Hidden-Aktivierungen zur Verfügung.
        single_trials = min(ACTIVATION_POSITION_TRIALS, capacity)

        for repetition, seed in enumerate(VALUE_SEEDS, start=1):

            add_config(
                configs,
                model,
                layer,
                "activation_overwrite",
                "varying_position",
                f"repetition_{repetition}",
                value_mode="random",
                seed=seed,
                random_positions={
                    "seed": POSITION_SEED,
                    "single_trials": single_trials,
                },
            )

        # === Variierende Injektionsanzahl ===

        percentages = (
            CNN_ACTIVATION_PERCENTAGES
            if model == "cnn"
            else MLP_ACTIVATION_PERCENTAGES
        )

        group_sizes = calculate_group_sizes(capacity, percentages)

        for repetition, (position_seed, value_seed) in enumerate(
            zip(POSITION_SEEDS, VALUE_SEEDS),
            start=1,
        ):

            add_config(
                configs,
                model,
                layer,
                "activation_overwrite",
                "varying_count",
                f"repetition_{repetition}",
                value_mode="random",
                seed=value_seed,
                random_positions={
                    "seed": position_seed,
                    "group_sizes": group_sizes,
                },
            )


# ===== GENERIERUNG =====

def build_configs():
    """Erstellt alle Experimentkonfigurationen im Arbeitsspeicher."""

    configs = {}

    generate_weight_configs(configs)
    generate_activation_configs(configs)

    return configs


def count_trials(config):
    """Ermittelt die Anzahl der Einzelversuche einer Konfiguration."""

    positions = config["injection"]["random_positions"]

    if "single_trials" in positions:
        return positions["single_trials"]

    return len(positions["group_sizes"])


# ===== PROGRAMMAUSFÜHRUNG =====

def main(argv=None):

    parser = argparse.ArgumentParser(
        description="Generiert die finalen Experimentkonfigurationen."
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
    )

    args = parser.parse_args(argv)
    output_dir = args.output_dir

    # Verhindert das Überschreiben bereits vorhandener Konfigurationen.
    if output_dir.exists() and (
        not output_dir.is_dir() or any(output_dir.iterdir())
    ):
        parser.error(f"Zielordner ist nicht leer: {output_dir}")

    configs = build_configs()

    # Erstellt für jede Konfiguration eine entsprechende JSON-Datei.
    for relative_path, config in configs.items():

        path = output_dir / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("x", encoding="utf-8") as file:
            json.dump(config, file, indent=4)
            file.write("\n")

    total_trials = sum(
        count_trials(config)
        for config in configs.values()
    )

    print(f"Konfigurationen: {len(configs)}")
    print(f"Einzelversuche: {total_trials}")
    print(f"Zielordner: {output_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())