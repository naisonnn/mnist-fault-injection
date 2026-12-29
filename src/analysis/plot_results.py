"""Visualisierung der statistischen Fehlerinjektionsergebnisse."""

import argparse
import sys
from pathlib import Path

import matplotlib

# Ermöglicht die Diagrammerstellung ohne grafische Benutzeroberfläche.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.ticker import FuncFormatter

from src.analysis.collect_results import (
    ANALYSIS_DIR,
    COMBINED_FILENAME,
)


# ===== ALLGEMEINE KONFIGURATION =====

DEFAULT_INPUT = ANALYSIS_DIR / "final" / COMBINED_FILENAME

EXPORT_FORMATS = ("png", "pdf")
EXPORT_DPI = 300

# Jede Schicht erhält eine konstante Farbe und Markerform.
STYLES = {
    ("cnn", "conv1"): ("#0072B2", "o"),
    ("cnn", "conv2"): ("#009E73", "s"),
    ("cnn", "pool1"): ("#E69F00", "^"),
    ("cnn", "classifier"): ("#D55E00", "D"),
    ("mlp", "hidden"): ("#A34F93", "v"),
}

plt.rcParams.update({
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})


# ===== HILFSFUNKTIONEN =====

def target_groups(data):
    """Gruppiert die Ergebnisse nach Modell und Schicht."""

    groups = dict(
        tuple(data.groupby(["model", "layer"], sort=False))
    )

    return [
        (target, groups[target])
        for target in STYLES
        if target in groups
    ]


def target_label(target):
    """Erzeugt einen lesbaren Namen für Modell und Schicht."""

    return f"{target[0].upper()} – {target[1]}"


def prepare_axis(axis, zero=True):
    """Legt eine einheitliche Darstellung der Diagrammachsen fest."""

    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)

    # Referenzlinie für einen Accuracy Loss von null.
    if zero:

        axis.axhline(
            0,
            color="0.5",
            linewidth=0.8,
            linestyle="--",
            zorder=0,
        )


def save_figure(fig, output_dir, name, title, note):
    """Speichert ein Diagramm in sämtlichen vorgesehenen Formaten."""

    fig.suptitle(
        title + ("\n" + note if note else ""),
        fontsize=12,
        fontweight="semibold",
    )

    for extension in EXPORT_FORMATS:

        fig.savefig(
            output_dir / f"{name}.{extension}",
            dpi=EXPORT_DPI,
            bbox_inches="tight",
        )

    # Gibt den durch das Diagramm belegten Arbeitsspeicher wieder frei.
    plt.close(fig)


# ===== GEWICHTS-BITFLIP: VARIIERENDE BITS =====

def plot_bit_sweep(data):
    """Visualisiert den Einfluss unterschiedlicher Bitpositionen."""

    groups = target_groups(data)

    fig, axes = plt.subplots(
        len(groups),
        1,
        figsize=(8, 2.4 * len(groups) + 1),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )

    for axis, (target, group) in zip(axes[:, 0], groups):

        group = group.sort_values("bit_index")
        color, marker = STYLES[target]

        axis.errorbar(
            group["bit_index"],
            group["accuracy_loss_pp_mean"],
            yerr=group["accuracy_loss_pp_std"],
            fmt=marker,
            color=color,
            capsize=3,
        )

        # Trennung zwischen Mantisse und Exponent.
        axis.axvline(
            22.5,
            color="0.6",
            linestyle=":",
        )

        # Trennung zwischen niedrigen und höheren Exponentenbits.
        axis.axvline(
            26.5,
            color="0.6",
            linestyle=":",
        )

        axis.set_title(target_label(target), loc="left")

        prepare_axis(axis)

    axes[-1, 0].set_xticks(range(12, 31))

    fig.supxlabel(
        "Bitposition (12–22: Mantisse; 23–30: Exponent)"
    )

    fig.supylabel("Accuracy Loss (pp)")

    return fig


# ===== GEWICHTS-BITFLIP: POSITIONSVERGLEICH =====

def plot_weight_position_summary(data):
    """Vergleicht die statistischen Ergebnisse beider Bitvarianten."""

    groups = target_groups(data)

    fig, axis = plt.subplots(
        figsize=(7, 4),
        layout="constrained",
    )

    variants = (
        ("bit_30", "Bit 30", "#0072B2", -0.12),
        (
            "random_upper_exponent",
            "Zufälliges Exponentenbit",
            "#D55E00",
            0.12,
        ),
    )

    for variant, label, color, offset in variants:

        selection = data[
            data["experiment_variant"] == variant
        ]

        if variant == "random_upper_exponent":

            bits = selection["bit_index"].unique()

            if len(bits) == 1:
                label += f" (Bit {int(bits[0])})"

        for index, (target, _) in enumerate(groups):

            selected_rows = selection[
                (selection["model"] == target[0])
                & (selection["layer"] == target[1])
            ]

            if len(selected_rows) != 1:

                raise ValueError(
                    f"Uneindeutige Bitvariante: {target}"
                )

            row = selected_rows.iloc[0]

            axis.errorbar(
                index + offset,
                row["accuracy_loss_pp_mean"],
                yerr=row["accuracy_loss_pp_std"],
                fmt="o",
                capsize=4,
                color=color,
                label=label if index == 0 else None,
            )

    axis.set_xticks(
        range(len(groups)),
        [target_label(target) for target, _ in groups],
    )

    axis.set_ylabel("Accuracy Loss (pp)")

    prepare_axis(axis)

    axis.legend(frameon=False)

    return fig


def plot_weight_position_pairs(data):
    """Vergleicht die beiden Bitvarianten an identischen Positionen."""

    groups = target_groups(data)

    fig, axes = plt.subplots(
        1,
        len(groups),
        figsize=(3.1 * len(groups), 3.7),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )

    # Gemeinsamer Wertebereich für beide Achsen.
    values = data[[
        "loss_random_bit_pp",
        "loss_bit_30_pp",
    ]].to_numpy()

    lower = min(0, values.min())
    upper = max(0, values.max())

    padding = max(0.1, (upper - lower) * 0.05)

    lower -= padding
    upper += padding

    for axis, (target, group) in zip(axes[0], groups):

        # Diagonale: Beide Bitvarianten verursachen denselben Loss.
        axis.plot(
            [lower, upper],
            [lower, upper],
            color="0.5",
            linestyle="--",
            linewidth=1,
        )

        axis.scatter(
            group["loss_random_bit_pp"],
            group["loss_bit_30_pp"],
            color=STYLES[target][0],
            alpha=0.65,
            s=22,
        )

        axis.set(
            xlim=(lower, upper),
            ylim=(lower, upper),
            aspect="equal",
        )

        axis.set_title(
            f"{target_label(target)} (n={len(group)})"
        )

        axis.grid(alpha=0.2)

    fig.supxlabel(
        "Accuracy Loss beim zufälligen Exponentenbit (pp)"
    )

    fig.supylabel("Accuracy Loss bei Bit 30 (pp)")

    return fig


# ===== AKTIVIERUNGSINJEKTION: INJEKTIONSWERTE =====

def plot_activation_values(data):
    """Visualisiert die Ergebnisse der unterschiedlichen Injektionswerte."""

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(8, 6),
        sharey=True,
        layout="constrained",
    )

    groups = target_groups(data)

    for axis, (target, group) in zip(axes.flat, groups):

        group = group.sort_values("injected_value")
        color, marker = STYLES[target]

        axis.errorbar(
            group["injected_value"],
            group["accuracy_loss_pp_mean"],
            yerr=group["accuracy_loss_pp_std"],
            fmt=marker,
            color=color,
            capsize=3,
        )

        axis.set_title(target_label(target))
        axis.set_xlabel("Injizierter Wert")

        prepare_axis(axis)

    fig.supylabel("Accuracy Loss (pp)")

    return fig


# ===== AKTIVIERUNGSINJEKTION: POSITIONEN =====

def plot_activation_locations(data):
    """Visualisiert die Streuung zwischen den Aktivierungspositionen."""

    groups = target_groups(data)

    fig, axis = plt.subplots(
        figsize=(8, 4.4),
        layout="constrained",
    )

    values = [
        group["accuracy_loss_pp_mean"].to_numpy()
        for _, group in groups
    ]

    boxes = axis.boxplot(
        values,
        positions=range(len(groups)),
        widths=0.5,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "black"},
    )

    # Reproduzierbare horizontale Verschiebung der Messpunkte.
    rng = np.random.default_rng(42)

    for index, ((target, group), box) in enumerate(
        zip(groups, boxes["boxes"])
    ):

        color = STYLES[target][0]

        box.set_facecolor(color)
        box.set_alpha(0.22)

        axis.scatter(
            index + rng.uniform(-0.13, 0.13, len(group)),
            group["accuracy_loss_pp_mean"],
            s=18,
            color=color,
            alpha=0.7,
        )

    axis.set_xticks(
        range(len(groups)),
        [
            f"{target_label(target)}\n(n={len(group)})"
            for target, group in groups
        ],
    )

    axis.set_ylabel(
        "Mittlerer Accuracy Loss pro Position (pp)"
    )

    prepare_axis(axis)

    return fig


# ===== VARIIERENDE INJEKTIONSANZAHL =====

def plot_count(data, method, metric):
    """Visualisiert den Einfluss des Anteils injizierter Werte."""

    fig, axis = plt.subplots(
        figsize=(7.2, 4.6),
        layout="constrained",
    )

    selection = data[
        data["method"] == method
    ]

    for target, group in target_groups(selection):

        group = group.sort_values("injection_fraction_pct")
        color, marker = STYLES[target]

        if group["injection_count"].duplicated().any():

            raise ValueError(
                f"Mehrdeutige Injektionsanzahlen: {target}"
            )

        axis.errorbar(
            group["injection_fraction_pct"],
            group[f"{metric}_mean"],
            yerr=group[f"{metric}_std"],
            fmt=marker + "-",
            color=color,
            capsize=3,
            linewidth=1.2,
            label=target_label(target),
        )

    # Logarithmische Skalierung für kleine und große Injektionsanteile.
    axis.set_xscale("log")

    axis.xaxis.set_major_formatter(
        FuncFormatter(lambda value, _: f"{value:g}")
    )

    axis.set_xlabel(
        "Anteil injizierter Gewichte / Aktivierungen (%)"
    )

    axis.set_ylabel(
        "Accuracy Loss (pp)"
        if metric == "accuracy_loss_pp"
        else "Klassifikationsgenauigkeit (%)"
    )

    prepare_axis(
        axis,
        zero=metric == "accuracy_loss_pp",
    )

    axis.legend(frameon=False)

    return fig


# ===== PROGRAMMAUSFÜHRUNG =====

def main(argv=None):

    parser = argparse.ArgumentParser(
        description="Erstellt Diagramme der Fehlerinjektionsexperimente."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
    )

    parser.add_argument(
        "--statistics-dir",
        type=Path,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
    )

    args = parser.parse_args(argv)

    input_path = args.input.resolve()

    statistics_dir = (
        args.statistics_dir.resolve()
        if args.statistics_dir is not None
        else input_path.parent / "statistics"
    )

    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else input_path.parent / "figures"
    )

    try:

        # Verhindert das Überschreiben bereits erstellter Diagramme.
        if output_dir.exists() and any(output_dir.iterdir()):

            raise ValueError(
                f"Diagrammordner ist nicht leer: {output_dir}"
            )

        # Ermittelt, ob die Diagramme Pilotdaten darstellen.
        metadata = pd.read_csv(
            input_path,
            usecols=["run_type", "samples"],
        )

        if (
            metadata.empty
            or metadata["run_type"].nunique(dropna=False) != 1
            or metadata["samples"].nunique(dropna=False) != 1
        ):
            raise ValueError("Uneinheitliche Versuchsbedingungen.")

        run_type = metadata["run_type"].iloc[0]

        if run_type not in ("pilot", "final"):

            raise ValueError(f"Unbekannter Lauftyp: {run_type}")

        samples = int(metadata["samples"].iloc[0])

        note = (
            f"Pilotlauf – nur {samples} Testbilder pro Versuch"
            if run_type == "pilot"
            else ""
        )

        # === Statistische Ergebnisse laden ===

        bit_sweep = pd.read_csv(
            statistics_dir / "weight_bit_sweep.csv"
        )

        weight_summary = pd.read_csv(
            statistics_dir / "weight_position_summary.csv"
        )

        weight_pairs = pd.read_csv(
            statistics_dir / "weight_position_paired.csv"
        )

        activation_values = pd.read_csv(
            statistics_dir / "activation_position_by_value.csv"
        )

        activation_locations = pd.read_csv(
            statistics_dir / "activation_position_by_location.csv"
        )

        counts = pd.read_csv(
            statistics_dir / "varying_count.csv"
        )

        output_dir.mkdir(parents=True, exist_ok=True)

        # === Diagramme definieren ===

        jobs = [
            (
                "weight_bit_sweep",
                "Gewichts-Bitflip: Einfluss der Bitposition (Mittelwert ± SD)",
                plot_bit_sweep,
                (bit_sweep,),
            ),
            (
                "weight_position_summary",
                "Gewichts-Bitflip: Positionsvergleich (Mittelwert ± SD)",
                plot_weight_position_summary,
                (weight_summary,),
            ),
            (
                "weight_position_paired",
                "Gewichts-Bitflip: Gepaarter Positionsvergleich",
                plot_weight_position_pairs,
                (weight_pairs,),
            ),
            (
                "activation_position_by_value",
                "Aktivierungsinjektion: Injektionswert (Mittelwert ± SD)",
                plot_activation_values,
                (activation_values,),
            ),
            (
                "activation_position_by_location",
                "Aktivierungsinjektion: Empfindlichkeit der Positionen",
                plot_activation_locations,
                (activation_locations,),
            ),
        ]

        # Anzahlvergleiche für beide Methoden und beide Kennzahlen.
        for method, prefix, label in (
            ("weight_bitflip", "weight", "Gewichts-Bitflip"),
            (
                "activation_overwrite",
                "activation",
                "Aktivierungsinjektion",
            ),
        ):

            jobs.extend([
                (
                    f"{prefix}_count_loss",
                    f"{label}: Genauigkeitsverlust (Mittelwert ± SD)",
                    plot_count,
                    (counts, method, "accuracy_loss_pp"),
                ),
                (
                    f"{prefix}_count_accuracy",
                    f"{label}: Klassifikationsgenauigkeit (Mittelwert ± SD)",
                    plot_count,
                    (counts, method, "accuracy_with_pct"),
                ),
            ])

        # === Diagramme generieren und speichern ===

        for filename, title, function, arguments in jobs:

            figure = function(*arguments)

            save_figure(
                figure,
                output_dir,
                filename,
                title,
                note,
            )

            print(f"Diagramm erstellt: {filename}")

        print(f"\nDiagramme: {len(jobs)}")
        print(f"Dateien: {len(jobs) * len(EXPORT_FORMATS)}")
        print(f"Zielordner: {output_dir}")

    except (OSError, ValueError, KeyError) as error:

        print(f"Fehler: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())