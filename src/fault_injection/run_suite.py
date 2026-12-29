"""Automatisierte Ausführung mehrerer Fehlerinjektionsexperimente."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

# Erhöht maximal erlaubte Größe eines CSV-Feldes beim Einlesen
csv.field_size_limit(64 * 1024 * 1024)


# ===== KONFIGURATION =====

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CONFIG_DIR = PROJECT_ROOT / "experiments" / "final"
RESULTS_DIR = PROJECT_ROOT / "results"

MANIFEST_FILENAME = "suite_manifest.json"
MANIFEST_VERSION = 1

EXPERIMENT_MODULE = "src.fault_injection.run_experiments"

FULL_DATASET_SIZE = 10_000

REQUIRED_CSV_FIELDS = (
    "model",
    "dataset",
    "method",
    "layer",
    "trial_index",
    "injection_count",
    "samples",
    "passed",
    "accuracy_without_pct",
    "accuracy_with_pct",
    "accuracy_loss_pp",
    "duration_seconds",
)


# ===== HILFSFUNKTIONEN =====

def read_json(path):
    """Liest eine JSON-Datei."""

    with path.open(encoding="utf-8-sig") as file:
        return json.load(file)


def calculate_sha256(path):
    """Berechnet die SHA-256-Prüfsumme einer Datei."""

    checksum = hashlib.sha256()

    with path.open("rb") as file:
        # Datei blockweise lesen, um den Speicherverbrauch gering zu halten.
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            checksum.update(chunk)

    return checksum.hexdigest()


def find_configs(config_dir):
    """Findet rekursiv alle JSON-Konfigurationen."""

    configs = sorted(config_dir.rglob("*.json"))

    if not configs:
        raise ValueError(
            f"Keine Experimentkonfigurationen gefunden: {config_dir}"
        )

    return configs


def get_expected_injection_counts(config):
    """Ermittelt die erwarteten Injektionsanzahlen pro Einzelversuch."""

    injection = config["injection"]

    if "random_positions" in injection:
        positions = injection["random_positions"]

        if "single_trials" in positions:
            return [1] * positions["single_trials"]

        return positions["group_sizes"]

    if "position_groups" in injection:
        return [
            len(group)
            for group in injection["position_groups"]
        ]

    return [1] * len(injection["positions"])


# ===== LAUFMANIFEST =====

def build_manifest(config_dir, configs, limit):
    """Erfasst die Konfigurationen und Checkpoints eines Suite-Laufs."""

    config_hashes = {}
    checkpoint_hashes = {}

    for config_path in configs:
        relative_path = config_path.relative_to(config_dir)

        config_hashes[relative_path.as_posix()] = (
            calculate_sha256(config_path)
        )

        config = read_json(config_path)
        checkpoint_name = config["checkpoint"]

        # Jeden Checkpoint nur einmal überprüfen.
        if checkpoint_name not in checkpoint_hashes:
            checkpoint_path = PROJECT_ROOT / checkpoint_name

            checkpoint_hashes[checkpoint_name] = (
                calculate_sha256(checkpoint_path)
            )

    return {
        "version": MANIFEST_VERSION,
        "limit": limit,
        "configs": config_hashes,
        "checkpoints": checkpoint_hashes,
    }


def prepare_output_dir(output_dir, manifest, resume):
    """Erstellt oder überprüft den Ergebnisordner eines Suite-Laufs."""

    manifest_path = output_dir / MANIFEST_FILENAME

    if resume:

        if not manifest_path.is_file():
            raise ValueError(
                f"Kein Laufmanifest gefunden: {manifest_path}"
            )

        existing_manifest = read_json(manifest_path)

        if existing_manifest != manifest:
            raise ValueError(
                "Der bestehende Lauf stimmt nicht mit den aktuellen "
                "Konfigurationen, Checkpoints oder dem Testlimit überein."
            )

        return

    # Ein neuer Lauf darf keine bisherigen Ergebnisse überschreiben.
    if output_dir.exists() and (
        not output_dir.is_dir() or any(output_dir.iterdir())
    ):
        raise ValueError(
            f"Ergebnisordner ist nicht leer: {output_dir}. "
            "Verwende --resume oder einen anderen Zielordner."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    with manifest_path.open("x", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4)
        file.write("\n")


# ===== EXPERIMENTAUSFÜHRUNG =====

def run_experiment(config_path, output_path=None, limit=None):
    """Ruft run_experiments.py in einem separaten Python-Prozess auf."""

    command = [
        sys.executable,
        "-m",
        EXPERIMENT_MODULE,
        "--config",
        str(config_path),
    ]

    if output_path is None:
        command.append("--check-config")

    else:
        command.extend(["--output", str(output_path)])

        if limit is not None:
            command.extend(["--limit", str(limit)])

    subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        check=True,
        text=True,
        capture_output=output_path is None,
        errors="replace",
    )


# ===== ERGEBNISVALIDIERUNG =====

def validate_result(result_path, config, limit):
    """Prüft, ob eine CSV-Datei ein vollständiges Experiment enthält."""

    expected_counts = get_expected_injection_counts(config)
    expected_samples = FULL_DATASET_SIZE if limit is None else limit

    with result_path.open(
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.DictReader(file, strict=True)

        if not set(REQUIRED_CSV_FIELDS).issubset(
            reader.fieldnames or []
        ):
            raise ValueError(
                f"Fehlende CSV-Spalten: {result_path}"
            )

        rows = list(reader)

    if len(rows) != len(expected_counts):
        raise ValueError(
            f"Unvollständiges Experiment: {result_path}. "
            f"Erwartet: {len(expected_counts)}, vorhanden: {len(rows)}."
        )

    trial_indices = []

    for row, expected_count in zip(rows, expected_counts):

        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"Unvollständige CSV-Zeile: {result_path}")

        if (
            row["model"] != config["model"]
            or row["dataset"] != config["dataset"]
            or row["method"] != config["injection"]["method"]
            or row["layer"] != config["injection"]["layer"]
        ):
            raise ValueError(
                f"Experimentparameter stimmen nicht überein: {result_path}"
            )

        if row["passed"] != "True":
            raise ValueError(
                f"Injektionsprüfung fehlgeschlagen: {result_path}"
            )

        if int(row["samples"]) != expected_samples:
            raise ValueError(
                f"Falsche Anzahl Testbilder: {result_path}"
            )

        if int(row["injection_count"]) != expected_count:
            raise ValueError(
                f"Falsche Injektionsanzahl: {result_path}"
            )

        trial_indices.append(int(row["trial_index"]))

    # Erlaubt fortlaufende Indizes ab 0 oder 1.
    if trial_indices not in (
        list(range(len(rows))),
        list(range(1, len(rows) + 1)),
    ):
        raise ValueError(
            f"Ungültige Versuchsindizes: {result_path}"
        )


# ===== SUITE =====

def run_suite(config_dir, output_dir, configs, limit, resume):

    if output_dir.is_relative_to(config_dir):
        raise ValueError(
            "Der Ergebnisordner darf nicht innerhalb "
            "des Konfigurationsordners liegen."
        )

    manifest = build_manifest(config_dir, configs, limit)

    prepare_output_dir(output_dir, manifest, resume)

    pending = []
    completed = 0

    # === Bereits vorhandene Ergebnisse prüfen ===

    for config_path in configs:
        relative_path = config_path.relative_to(config_dir)

        result_path = (
            output_dir
            / relative_path.with_suffix(".csv")
        )

        config = read_json(config_path)

        if result_path.exists():
            validate_result(result_path, config, limit)
            completed += 1

        else:
            pending.append((config_path, result_path, config))

    print(f"\nKonfigurationen insgesamt: {len(configs)}")
    print(f"Bereits abgeschlossen: {completed}")
    print(f"Noch ausstehend: {len(pending)}")

    start_time = perf_counter()

    # === Ausstehende Experimente ausführen ===

    for config_path, result_path, config in pending:

        print(
            f"\n[{completed + 1}/{len(configs)}] "
            f"{config_path.relative_to(config_dir)}",
            flush=True,
        )

        result_path.parent.mkdir(parents=True, exist_ok=True)

        # Zunächst in einem temporären Verzeichnis arbeiten.
        with TemporaryDirectory(
            dir=result_path.parent,
            prefix=".running-",
        ) as temp_dir:

            temporary_result = Path(temp_dir) / result_path.name

            run_experiment(
                config_path,
                output_path=temporary_result,
                limit=limit,
            )

            # Ergebnis erst nach erfolgreicher Prüfung übernehmen.
            validate_result(temporary_result, config, limit)

            if result_path.exists():
                raise ValueError(
                    f"Ergebnisdatei existiert bereits: {result_path}"
                )

            temporary_result.rename(result_path)

        completed += 1

        elapsed = perf_counter() - start_time

        print(
            f"Abgeschlossen: {completed}/{len(configs)} | "
            f"Laufzeit: {elapsed / 60:.2f} min",
            flush=True,
        )

    print("\nExperiment-Suite erfolgreich abgeschlossen.")
    print(f"Ergebnisordner: {output_dir}")


# ===== PROGRAMMAUSFÜHRUNG =====

def main(argv=None):

    parser = argparse.ArgumentParser(
        description="Führt eine vollständige Experiment-Suite aus."
    )

    parser.add_argument(
        "--config-dir",
        type=Path,
        default=DEFAULT_CONFIG_DIR,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
    )

    parser.add_argument(
        "--limit",
        type=int,
    )

    mode = parser.add_mutually_exclusive_group()

    mode.add_argument("--check-config", action="store_true")
    mode.add_argument("--resume", action="store_true")

    args = parser.parse_args(argv)

    if args.limit is not None and not 1 <= args.limit <= FULL_DATASET_SIZE:
        parser.error("--limit muss zwischen 1 und 10000 liegen.")

    config_dir = args.config_dir.resolve()

    # Pilotläufe und finale Experimente getrennt abspeichern.
    if args.output_dir is not None:
        output_dir = args.output_dir.resolve()

    elif args.limit is not None:
        output_dir = RESULTS_DIR / "pilot" / f"limit_{args.limit}"

    else:
        output_dir = RESULTS_DIR / "final"

    try:
        configs = find_configs(config_dir)

        # Zunächst sämtliche Konfigurationen validieren.
        print(f"Prüfe {len(configs)} Konfigurationen ...")

        for index, config_path in enumerate(configs, start=1):

            print(
                f"[{index}/{len(configs)}] "
                f"{config_path.relative_to(config_dir)}",
                flush=True,
            )

            run_experiment(config_path)

        print("\nAlle Konfigurationen sind gültig.")

        if args.check_config:
            return 0

        run_suite(
            config_dir,
            output_dir,
            configs,
            args.limit,
            args.resume,
        )

    except subprocess.CalledProcessError as error:

        if error.stdout:
            print(error.stdout)

        if error.stderr:
            print(error.stderr, file=sys.stderr)

        print(
            f"Experiment fehlgeschlagen (Exit-Code {error.returncode}).",
            file=sys.stderr,
        )

        return 1

    except (OSError, ValueError, csv.Error) as error:
        print(f"Fehler: {error}", file=sys.stderr)
        return 1

    except KeyboardInterrupt:
        print("\nExperiment-Suite abgebrochen.")
        print("Begonnene Suite-Läufe können mit --resume fortgesetzt werden.")
        return 130

    return 0


if __name__ == "__main__":
    raise SystemExit(main())