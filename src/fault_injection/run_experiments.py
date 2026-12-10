"""Aus einer JSON-Konfiguration je Position einen Aktivierungsversuch ausführen."""

import argparse
import csv
from pathlib import Path

from src.fault_injection.experiment_config import read_config, resolve_positions

PROJECT_ROOT = Path(__file__).resolve().parents[2]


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


def result_row(config, target, coordinates, result, batch_index):
    position = dict(zip(target.axis_sizes, coordinates))
    valid_pairs = result["valid_pairs"]
    return {
        "model": config.model,
        "checkpoint": config.checkpoint.as_posix(),
        "dataset": config.dataset,
        "split_seed": config.split_seed,
        "method": config.method,
        "layer": config.layer,
        "batch": batch_index,
        "channel": position.get("channel"),
        "row": position.get("row"),
        "column": position.get("column"),
        "neuron": position.get("neuron"),
        "injected_value": config.value,
        "samples": result["total"],
        "accuracy_without_pct": round(100 * result["accuracy"], 8),
        "accuracy_with_pct": round(100 * result["faulty_accuracy"], 8),
        "accuracy_loss_pp": round(100 * (result["accuracy"] - result["faulty_accuracy"]), 8),
        "changed_predictions": result["changed_predictions"],
        "valid_pairs": valid_pairs,
        "changed_predictions_pct": (
            round(100 * result["changed_predictions"] / valid_pairs, 8) if valid_pairs else None
        ),
        "invalid_reference": result["invalid_reference"],
        "invalid_faulty": result["invalid_faulty"],
        "verified_injections": result["verified_injections"],
        "unchanged_targets": result["unchanged_targets"],
        "passed": result["passed"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Pfad zur Versuchskonfiguration (JSON)")
    parser.add_argument("--limit", type=int, help="Bildzahl für einen Probelauf")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="Pfad zur neuen Ergebnis-CSV")
    mode.add_argument("--check-config", action="store_true", help="Nur Konfiguration und Checkpoint prüfen")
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

    from src.fault_injection.activation_overwrite import (
        BATCH_INDEX,
        evaluate_activation_overwrite,
        prepare_activation_target,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        target = prepare_activation_target(
            config.model, config.checkpoint, device, config.layer, config.value
        )
        # Auch den letzten Listeneintrag prüfen, bevor der erste Versuch läuft.
        positions = resolve_positions(config.positions, target.axis_sizes, config.layer)
        if args.check_config:
            print(f"Konfiguration gültig: {config.model}/{config.layer}, {len(positions)} Einzelversuche.")
            return 0
        dataset = load_dataset(config, args.limit)
    except ValueError as error:
        parser.error(str(error))

    print(f"Datensatz: {config.dataset} | Bilder: {len(dataset)} | Gerät: {device}")
    rows = []
    for coordinates in positions:
        result = evaluate_activation_overwrite(target, dataset, coordinates)
        rows.append(result_row(config, target, coordinates, result, BATCH_INDEX))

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
