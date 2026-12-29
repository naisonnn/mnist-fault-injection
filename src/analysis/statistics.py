"""Deskriptive statistische Auswertung der Fehlerinjektionsexperimente."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.collect_results import (
    ANALYSIS_DIR,
    COMBINED_FILENAME,
)


# ===== KONFIGURATION =====

DEFAULT_INPUT = ANALYSIS_DIR / "final" / COMBINED_FILENAME

BASE_GROUPS = [
    "method",
    "model",
    "layer",
    "experiment_family",
]

BIT_FAMILIES = (
    "upper_exponent",
    "lower_exponent",
    "upper_mantissa",
)

NUMERIC_FIELDS = (
    "trial_index",
    "samples",
    "accuracy_without_pct",
    "accuracy_with_pct",
    "accuracy_loss_pp",
    "changed_predictions_pct",
    "new_errors",
    "invalid_faulty",
    "duration_seconds",
    "injection_count",
    "target_capacity",
    "injection_fraction_pct",
    "bit_index",
    "injection_seed",
    "injected_value",
)

REQUIRED_FIELDS = (
    *BASE_GROUPS,
    *NUMERIC_FIELDS,
    "config_file",
    "experiment_variant",
    "positions",
    "run_type",
    "dataset",
    "passed",
)


# ===== DATENVORBEREITUNG =====

def prepare_data(data):
    """Prüft die Messdaten und berechnet zusätzliche Kennzahlen."""

    missing = set(REQUIRED_FIELDS) - set(data.columns)

    if missing:
        raise ValueError(
            f"Fehlende Spalten: {', '.join(sorted(missing))}"
        )

    if data.empty:
        raise ValueError("Keine Versuchsergebnisse vorhanden.")

    # Ursprünglichen DataFrame nicht verändern.
    data = data.copy()

    if not data["passed"].astype(str).str.lower().eq("true").all():
        raise ValueError(
            "Mindestens eine Injektionsprüfung ist fehlgeschlagen."
        )

    # Numerische Spalten explizit in Zahlen umwandeln.
    for field in NUMERIC_FIELDS:

        data[field] = pd.to_numeric(
            data[field],
            errors="raise",
        )

    # Verhindert das Vermischen unterschiedlicher Versuchsbedingungen.
    if (
        data["run_type"].nunique(dropna=False) != 1
        or data["samples"].nunique(dropna=False) != 1
        or data["dataset"].nunique(dropna=False) != 1
    ):
        raise ValueError(
            "Unterschiedliche Laufbedingungen im Datensatz."
        )

    if data.duplicated(["config_file", "trial_index"]).any():

        raise ValueError(
            "Doppelte Einzelversuche im Datensatz."
        )

    # Einige Felder sind abhängig von der Injektionsmethode optional.
    mandatory = [
        field
        for field in NUMERIC_FIELDS
        if field not in (
            "bit_index",
            "injection_seed",
            "injected_value",
            "changed_predictions_pct",
        )
    ]

    if (
        not np.isfinite(data[mandatory].to_numpy(dtype=float)).all()
        or (data["samples"] <= 0).any()
    ):
        raise ValueError("Ungültige numerische Messwerte.")

    # Anteil neu entstandener Fehler an allen ausgewerteten Bildern.
    data["new_errors_pct"] = (
        100 * data["new_errors"] / data["samples"]
    )

    # Anteil ungültiger Vorhersagen des fehlerhaften Modells.
    data["invalid_faulty_pct"] = (
        100 * data["invalid_faulty"] / data["samples"]
    )

    return data


# ===== STATISTISCHE KENNZAHLEN =====

def summarize(data, group_fields):
    """Berechnet statistische Kennzahlen für jede definierte Gruppe."""

    return data.groupby(
        group_fields,
        dropna=False,
        as_index=False,
    ).agg(

        n_trials=("accuracy_loss_pp", "size"),

        accuracy_without_pct_mean=(
            "accuracy_without_pct", "mean"
        ),

        accuracy_with_pct_mean=(
            "accuracy_with_pct", "mean"
        ),

        accuracy_with_pct_std=(
            "accuracy_with_pct", "std"
        ),

        accuracy_loss_pp_mean=(
            "accuracy_loss_pp", "mean"
        ),

        accuracy_loss_pp_std=(
            "accuracy_loss_pp", "std"
        ),

        accuracy_loss_pp_median=(
            "accuracy_loss_pp", "median"
        ),

        accuracy_loss_pp_min=(
            "accuracy_loss_pp", "min"
        ),

        accuracy_loss_pp_max=(
            "accuracy_loss_pp", "max"
        ),

        changed_predictions_pct_mean=(
            "changed_predictions_pct", "mean"
        ),

        changed_predictions_pct_n=(
            "changed_predictions_pct", "count"
        ),

        new_errors_pct_mean=(
            "new_errors_pct", "mean"
        ),

        invalid_faulty_pct_mean=(
            "invalid_faulty_pct", "mean"
        ),

        duration_seconds_mean=(
            "duration_seconds", "mean"
        ),
    )


# ===== GEPAARTER POSITIONSVERGLEICH =====

def compare_weight_positions(data):
    """Vergleicht Bitflips an identischen Gewichtspositionen."""

    keys = ["model", "layer", "positions"]

    # Ergebnisse der Experimente mit festem Bit 30.
    fixed = data[
        data["experiment_variant"] == "bit_30"
    ][keys + ["accuracy_loss_pp"]].rename(
        columns={
            "accuracy_loss_pp": "loss_bit_30_pp",
        }
    )

    # Ergebnisse der Experimente mit zufälligem Exponentenbit.
    random = data[
        data["experiment_variant"] == "random_upper_exponent"
    ][keys + ["bit_index", "accuracy_loss_pp"]].rename(
        columns={
            "bit_index": "random_bit_index",
            "accuracy_loss_pp": "loss_random_bit_pp",
        }
    )

    # Beide Versuchsergebnisse anhand ihrer tatsächlichen Position verbinden.
    paired = fixed.merge(
        random,
        on=keys,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    # Jede Gewichtsposition muss in beiden Experimentvarianten vorkommen.
    if (
        not paired["_merge"].eq("both").all()
        or len(paired) * 2 != len(data)
    ):
        raise ValueError(
            "Gewichtspositionsversuche lassen sich nicht eindeutig paaren."
        )

    paired = paired.drop(columns="_merge")

    # Positiver Wert: Bit 30 verursacht einen größeren Accuracy Loss.
    paired["loss_difference_pp"] = (
        paired["loss_bit_30_pp"]
        - paired["loss_random_bit_pp"]
    )

    return paired.sort_values(keys).reset_index(drop=True)


# ===== STATISTISCHE AUSWERTUNG =====

def build_statistics(data):
    """Erstellt für jede Experimentfamilie statistische Ergebnistabellen."""

    data = prepare_data(data)

    # Injektionsmethoden voneinander trennen.
    weights = data[
        data["method"] == "weight_bitflip"
    ]

    activations = data[
        data["method"] == "activation_overwrite"
    ]

    # === Gewichts-Bitflip: variierende Bits ===

    bit_sweep = weights[
        weights["experiment_family"].isin(BIT_FAMILIES)
    ]

    # === Gewichts-Bitflip: variierende Positionen ===

    weight_positions = weights[
        weights["experiment_family"] == "varying_position"
    ]

    # === Aktivierungsinjektion: variierende Positionen ===

    activation_positions = activations[
        activations["experiment_family"] == "varying_position"
    ]

    # === Beide Methoden: variierende Injektionsanzahl ===

    counts = data[
        data["experiment_family"] == "varying_count"
    ]

    return {

        "weight_bit_sweep.csv": summarize(
            bit_sweep,
            BASE_GROUPS + ["bit_index"],
        ),

        "weight_position_summary.csv": summarize(
            weight_positions,
            BASE_GROUPS + [
                "experiment_variant",
                "bit_index",
            ],
        ),

        "weight_position_paired.csv": compare_weight_positions(
            weight_positions
        ),

        "activation_position_by_value.csv": summarize(
            activation_positions,
            BASE_GROUPS + [
                "injection_seed",
                "injected_value",
            ],
        ),

        "activation_position_by_location.csv": summarize(
            activation_positions,
            BASE_GROUPS + ["positions"],
        ),

        "varying_count.csv": summarize(
            counts,
            BASE_GROUPS + [
                "bit_index",
                "target_capacity",
                "injection_count",
                "injection_fraction_pct",
            ],
        ),
    }


# ===== PROGRAMMAUSFÜHRUNG =====

def main(argv=None):

    parser = argparse.ArgumentParser(
        description="Berechnet Statistiken der Fehlerinjektionsexperimente."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
    )

    args = parser.parse_args(argv)

    input_path = args.input.resolve()

    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else input_path.parent / "statistics"
    )

    try:

        data = pd.read_csv(input_path)

        results = build_statistics(data)

        # Verhindert das Überschreiben bereits berechneter Statistiken.
        for filename in results:

            if (output_dir / filename).exists():

                raise ValueError(
                    f"Statistikdatei existiert bereits: {filename}"
                )

        output_dir.mkdir(parents=True, exist_ok=True)

        print(f"Ausgewertete Einzelversuche: {len(data)}")

        for filename, table in results.items():

            output_path = output_dir / filename

            table.to_csv(
                output_path,
                index=False,
                mode="x",
            )

            print(f"{filename}: {len(table)} Zeilen")

        print(f"\nErgebnisordner: {output_dir}")

    except (OSError, ValueError, KeyError) as error:

        print(f"Fehler: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())