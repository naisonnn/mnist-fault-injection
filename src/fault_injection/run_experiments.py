"""Aus einer JSON-Konfiguration je Position einen Aktivierungsversuch ausführen."""

import argparse
import csv
import json
import math
from time import perf_counter
from pathlib import Path
from dataclasses import replace

from src.fault_injection.experiment_config import read_config, resolve_trials

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CALIBRATION_SPLIT_SEED = 42

def load_dataset(config, limit):
    import torch
    from torch.utils.data import Subset, random_split

    from src.data.mnist import load_mnist

    if config.dataset == "validation":
        _, dataset = random_split(
            load_mnist(train=True),
            [50_000, 10_000],
            generator=torch.Generator().manual_seed(config.split_seed),
        )
    else:
        dataset = load_mnist(train=False)

    if limit is not None:
        if limit > len(dataset):
            raise ValueError(f"--limit: Der Datensatz enthält nur {len(dataset)} Bilder.")
        dataset = Subset(dataset, range(limit))
    return dataset


def prepare_random_activation(config, target):
    """Kalibriert bei Bedarf den zufälligen Aktivierungswert."""

    if config.value_mode != "random":
        return None

    from src.fault_injection.activation_overwrite import (
        calibrate_activation_target,
    )

    # Für die Kalibrierung werden Validierungsdaten verwendet.
    calibration_seed = (
        config.split_seed
        if config.split_seed is not None
        else DEFAULT_CALIBRATION_SPLIT_SEED
    )

    calibration_config = replace(
        config,
        dataset="validation",
        split_seed=calibration_seed,
    )

    # Die Kalibrierung verwendet immer sämtliche Validierungsbilder.
    calibration_dataset = load_dataset(
        calibration_config,
        limit=None,
    )

    calibrate_activation_target(
        target,
        calibration_dataset,
        config.injection_seed,
    )

    return calibration_seed


def result_row(config, target, coordinate_group, result, batch_size=None,
               calibration_split_seed=None, trial_index=None):
    positions = [
        dict(zip(target.axis_sizes, coordinates))
        for coordinates in coordinate_group
    ]

    # Separate Koordinatenspalten nur bei einer Einzelposition befüllen.
    position = positions[0] if len(positions) == 1 else {}

    valid_pairs = result["valid_pairs"]

    target_capacity = math.prod(target.axis_sizes.values())

    return {
        "model": config.model,
        "checkpoint": config.checkpoint.as_posix(),
        "dataset": config.dataset,
        "split_seed": config.split_seed,
        "method": config.method,
        "layer": config.layer,
        "trial_index": trial_index,
        "injection_count": len(positions),
        "target_capacity": target_capacity,
        "injection_fraction_pct": round(
            100 * len(positions) / target_capacity,
            8,
        ),
        "positions": json.dumps(positions),
        "position_mode": (
            "random_positions"
            if config.random_positions is not None
            else "position_groups"
            if config.position_groups is not None
            else "positions"
        ),
        "position_seed": (
            config.random_positions.seed
            if config.random_positions is not None
            else None
        ),
        "batch_size": batch_size,
        "channel": position.get("channel"),
        "row": position.get("row"),
        "column": position.get("column"),
        "neuron": position.get("neuron"),
        "out_channel": position.get("out_channel"),
        "in_channel": position.get("in_channel"),
        "kernel_row": position.get("kernel_row"),
        "kernel_column": position.get("kernel_column"),
        "out_feature": position.get("out_feature"),
        "in_feature": position.get("in_feature"),
        "value_mode": config.value_mode,
        "injection_seed": config.injection_seed,
        "calibration_split_seed": calibration_split_seed,
        "activation_min": getattr(target, "min_value", None),
        "activation_max": getattr(target, "max_value", None),
        "injected_value": (
            target.value
            if config.method == "activation_overwrite"
            else None
        ),
        "bit_index": config.bit_index,
        "bit_mode": (
            "random"
            if config.random_bit is not None
            else "fixed"
            if config.method == "weight_bitflip"
            else None
        ),
        "bit_seed": (
            config.random_bit.seed
            if config.random_bit is not None
            else None
        ),
        "bit_min": (
            config.random_bit.min_bit
            if config.random_bit is not None
            else None
        ),
        "bit_max": (
            config.random_bit.max_bit
            if config.random_bit is not None
            else None
        ),
        "weight_bits_before": result.get("weight_bits_before"),
        "weight_bits_after": result.get("weight_bits_after"),
        "samples": result["total"],
        "accuracy_without_pct": round(100 * result["accuracy"], 8),
        "accuracy_with_pct": round(100 * result["faulty_accuracy"], 8),
        "accuracy_loss_pp": round(100 * (result["accuracy"] - result["faulty_accuracy"]), 8),
        "changed_predictions": result["changed_predictions"],
        "valid_pairs": valid_pairs,
        "changed_predictions_pct": (
            round(100 * result["changed_predictions"] / valid_pairs, 8)
            if valid_pairs else None
        ),
        "invalid_reference": result["invalid_reference"],
        "invalid_faulty": result["invalid_faulty"],
        "injections_attempted": result["injections_attempted"],
        "verified_injections": result["verified_injections"],
        "unchanged_targets": result["unchanged_targets"],
        "passed": result["passed"],
        "new_errors": result["new_errors"],
        "duration_seconds": round(
            result["duration_seconds"],
            3,
        ),
    }


def prepare_method(config, device):
    """Liefert vorbereitetes Injektionsziel, die passende Auswertungsfunktion und die
    Batchgröße für die Ausgabedatei (.csv)."""
    from src.fault_injection.evaluation import BATCH_SIZE

    common = (config.model, config.checkpoint, device, config.layer)

    # Aktivierungsinjektion
    if config.method == "activation_overwrite":
        from src.fault_injection.activation_overwrite import (
            evaluate_activation_group,
            prepare_activation_target,
        )

        return (
            prepare_activation_target(*common, config.value),
            evaluate_activation_group,
            BATCH_SIZE,
        )

    # Gewicht-Bitflips
    from src.fault_injection.weight_bitflip import (
    evaluate_weight_bitflip_group,
    prepare_weight_target,
)

    target = prepare_weight_target(*common, config.bit_index)

    return target, evaluate_weight_bitflip_group, BATCH_SIZE


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, 
                        help="Pfad zur Versuchskonfiguration (JSON)")
    parser.add_argument("--limit", type=int, help="Bildzahl für einen Probelauf")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="Pfad zur neuen Ergebnis-CSV")
    mode.add_argument("--check-config", action="store_true", 
                      help="Nur Konfiguration und Checkpoint prüfen")
    args = parser.parse_args(argv)

    if args.limit is not None:
        if not 1 <= args.limit <= 10_000:
            parser.error("--limit muss zwischen 1 und 10000 liegen.")
        if args.check_config:
            parser.error("--limit gehört zum Messlauf und wird mit --output verwendet.")
    if args.output is not None and args.output.exists():
        parser.error(f"Die Ausgabedatei existiert bereits: {args.output}")

    try:
        config = read_config(args.config, PROJECT_ROOT)
    except ValueError as error:
        parser.error(str(error))

    # Syntaxfehler und unbekannte Felder melden, bevor PyTorch geladen wird.
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        target, evaluate, batch_size = prepare_method(config, device)
        
        # Auch den letzten Listeneintrag prüfen, bevor der erste Versuch läuft.
        # Alle Versuche und deren Positionen vor der Ausführung überprüfen.
        trials = resolve_trials(
            config,
            target.axis_sizes,
        )

        if args.check_config:
            print(
                f"Konfiguration gültig: "
                f"{config.model}/{config.layer}, "
                f"{len(trials)} Versuche."
            )

            print(
                "Injektionsanzahlen pro Versuch:",
                [len(group) for group in trials],
            )

            if config.method == "weight_bitflip":
                print(f"Ausgewählte Bitposition: {config.bit_index}")

                if config.random_bit is not None:
                    print(
                        f"Bitbereich: "
                        f"{config.random_bit.min_bit} bis "
                        f"{config.random_bit.max_bit} "
                        f"(Seed: {config.random_bit.seed})"
                    )

            return 0
        
        dataset = load_dataset(config, args.limit)
        calibration_split_seed = prepare_random_activation(config, target)
    except ValueError as error:
        parser.error(str(error))

    print(f"Datensatz: {config.dataset} | Bilder: {len(dataset)} | Gerät: {device}")
    rows = []

    for trial_index, coordinate_group in enumerate(trials, start=1):
        print(f"\n===== Versuch {trial_index}/{len(trials)} =====")

        start_time = perf_counter()

        result = evaluate(
            target,
            dataset,
            coordinate_group,
        )

        result["duration_seconds"] = (
            perf_counter() - start_time
        )

        rows.append(
            result_row(
                config,
                target,
                coordinate_group,
                result,
                batch_size,
                calibration_split_seed,
                trial_index,
            )
        )

    # Erst nach der Auswertung schreiben. Modus "x" schützt vorhandene Dateien.
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    except OSError as error:
        parser.error(f"Ergebnis-CSV konnte nicht geschrieben werden: {error}")
    print(f"Ergebnisse gespeichert: {args.output}")
    return 0 if all(row["passed"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
