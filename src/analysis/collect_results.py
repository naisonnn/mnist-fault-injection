"""Führt die CSV-Ergebnisse einer Experiment-Suite zusammen."""

import argparse
import csv
import sys
from pathlib import Path

from src.fault_injection.run_suite import (
    DEFAULT_CONFIG_DIR,
    RESULTS_DIR,
    MANIFEST_FILENAME,
    MANIFEST_VERSION,
    calculate_sha256,
    read_json,
    validate_result,
)


# ===== KONFIGURATION =====

DEFAULT_RESULTS_DIR = RESULTS_DIR / "final"
ANALYSIS_DIR = RESULTS_DIR / "analysis"

COMBINED_FILENAME = "combined.csv"

METADATA_FIELDS = (
    "config_file",
    "experiment_family",
    "experiment_variant",
    "run_type",
    "suite_limit",
)


# ===== ERGEBNISSE ZUSAMMENFÜHREN =====

def collect_results(config_dir, results_dir):
    """Überprüft und sammelt sämtliche Ergebnisse einer Experiment-Suite."""

    manifest_path = results_dir / MANIFEST_FILENAME
    manifest = read_json(manifest_path)

    if manifest["version"] != MANIFEST_VERSION:
        raise ValueError("Nicht unterstützte Manifestversion.")

    limit = manifest["limit"]

    run_type = "final" if limit is None else "pilot"

    combined_rows = []
    csv_fields = None

    config_hashes = manifest["configs"]

    if not config_hashes:
        raise ValueError("Das Laufmanifest enthält keine Konfigurationen.")

    # Alle Konfigurationen anhand des Laufmanifests durchlaufen.
    for relative_name, expected_hash in sorted(config_hashes.items()):

        relative_path = Path(relative_name)

        config_path = config_dir / relative_path

        result_path = (
            results_dir
            / relative_path.with_suffix(".csv")
        )

        # === Konfiguration überprüfen ===

        if calculate_sha256(config_path) != expected_hash:
            raise ValueError(
                f"Konfiguration wurde nachträglich verändert: {config_path}"
            )

        config = read_json(config_path)

        # === Ergebnisdatei überprüfen ===

        if not result_path.is_file():
            raise ValueError(
                f"Fehlende Ergebnisdatei: {result_path}"
            )

        validate_result(result_path, config, limit)

        # === Ergebnisdatei einlesen ===

        with result_path.open(
            encoding="utf-8-sig",
            newline="",
        ) as file:

            reader = csv.DictReader(file, strict=True)

            current_fields = tuple(reader.fieldnames or [])

            if csv_fields is None:

                # Spaltenstruktur anhand der ersten CSV-Datei festlegen.
                csv_fields = current_fields

                if set(METADATA_FIELDS).intersection(csv_fields):
                    raise ValueError(
                        "Metadaten kollidieren mit bestehenden CSV-Spalten."
                    )

            elif current_fields != csv_fields:

                raise ValueError(
                    f"Abweichende CSV-Struktur: {result_path}"
                )

            # Jede Zeile entspricht einem Einzelversuch.
            for row in reader:

                combined_rows.append({
                    "config_file": relative_path.as_posix(),
                    "experiment_family": relative_path.parent.name,
                    "experiment_variant": relative_path.stem,
                    "run_type": run_type,
                    "suite_limit": limit,
                    **row,
                })

    return METADATA_FIELDS + csv_fields, combined_rows, manifest


# ===== ERGEBNISDATEI SPEICHERN =====

def write_combined_results(output_path, fieldnames, rows):
    """Speichert den zusammengeführten Datensatz als CSV-Datei."""

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Modus "x" verhindert das Überschreiben vorhandener Dateien.
    with output_path.open(
        "x",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)


# ===== PROGRAMMAUSFÜHRUNG =====

def main(argv=None):

    parser = argparse.ArgumentParser(
        description="Führt die Ergebnisse einer Experiment-Suite zusammen."
    )

    parser.add_argument(
        "--config-dir",
        type=Path,
        default=DEFAULT_CONFIG_DIR,
    )

    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
    )

    parser.add_argument(
        "--output",
        type=Path,
    )

    args = parser.parse_args(argv)

    config_dir = args.config_dir.resolve()
    results_dir = args.results_dir.resolve()

    try:

        fieldnames, rows, manifest = collect_results(
            config_dir,
            results_dir,
        )

        limit = manifest["limit"]

        # Pilotdaten und finale Ergebnisse getrennt abspeichern.
        if args.output is not None:

            output_path = args.output.resolve()

        elif limit is None:

            output_path = (
                ANALYSIS_DIR
                / "final"
                / COMBINED_FILENAME
            )

        else:

            output_path = (
                ANALYSIS_DIR
                / f"pilot_limit_{limit}"
                / COMBINED_FILENAME
            )

        if output_path.is_relative_to(results_dir):
            raise ValueError(
                "Die gemeinsame CSV-Datei muss außerhalb "
                "des ursprünglichen Ergebnisordners liegen."
            )

        write_combined_results(output_path, fieldnames, rows)

        print(f"Konfigurationen: {len(manifest['configs'])}")
        print(f"Einzelversuche: {len(rows)}")
        print(f"Ergebnisdatei: {output_path}")

    except (OSError, ValueError, csv.Error, KeyError) as error:

        print(f"Fehler: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())