"""JSON-Konfiguration lesen und prüfen, ohne PyTorch oder MNIST zu laden."""

import json
import math
from dataclasses import dataclass
from difflib import get_close_matches
from pathlib import Path

MODEL_NAMES = ("cnn", "mlp")
METHOD_NAMES = ("activation_overwrite", "weight_bitflip")
ACTIVATION_FIELDS = ("channel", "row", "column", "neuron")
CONV_WEIGHT_FIELDS = ("out_channel", "in_channel", "kernel_row", "kernel_column")
LINEAR_WEIGHT_FIELDS = ("out_feature", "in_feature")


@dataclass(frozen=True)
class ExperimentConfig:
    model: str
    checkpoint: Path
    dataset: str
    split_seed: int | None
    method: str
    layer: str
    value: float | None     # für Aktivierungsinjektionen
    bit_index: int | None   # für Gewichts-Bitflip-Injektionen
    positions: tuple[dict[str, int], ...]
    value_mode: str | None = None
    injection_seed: int | None = None


def suggestion(value, allowed):
    match = get_close_matches(value, allowed, n=1)
    return f" Meintest du '{match[0]}'?" if match else ""


def check_fields(obj, path, required, optional=()):
    if not isinstance(obj, dict):
        raise ValueError(f"{path}: Erwartet wird ein JSON-Objekt.")
    allowed = (*required, *optional)
    for key in obj:
        if key in ("batch", "batch_index", "batch_size"):
            raise ValueError(f"{path}.{key}: Der Batch ist fest (Index 0, Größe 1).")
        if key not in allowed:
            raise ValueError(
                f"{path}.{key}: Unbekanntes Feld.{suggestion(key, allowed)} "
                f"Erlaubt: {', '.join(allowed)}."
            )
    missing = [key for key in required if key not in obj]
    if missing:
        raise ValueError(f"{path}: Pflichtfeld fehlt: {', '.join(missing)}.")


def choice(value, path, allowed):
    if value not in allowed:
        hint = suggestion(value, allowed) if isinstance(value, str) else ""
        raise ValueError(f"{path}: {value!r} ist nicht erlaubt.{hint} Erlaubt: {', '.join(allowed)}.")
    return value


def read_config(path, project_root):
    try:
        # utf-8-sig akzeptiert bei Bedarf auch das Windows-UTF-8-BOM.
        with path.open(encoding="utf-8-sig") as file:
            raw = json.load(file)
    except json.JSONDecodeError as error:
        raise ValueError(f"{path}: Ungültiges JSON in Zeile {error.lineno}, Spalte {error.colno}: {error.msg}") from error
    except (OSError, UnicodeError) as error:
        raise ValueError(f"{path}: Konfiguration konnte nicht gelesen werden: {error}") from error

    check_fields(
        raw,
        "config",
        ("model", "checkpoint", "dataset", "injection"),
        ("split_seed",),
    )

    model = choice(raw["model"], "model", MODEL_NAMES)
    dataset = choice(raw["dataset"], "dataset", ("validation", "test"))

    seed = raw.get("split_seed")
    if dataset == "validation":
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("split_seed: Für 'validation' ist eine Ganzzahl von 0 bis 2**64 - 1 erforderlich.")
    elif "split_seed" in raw:
        raise ValueError("split_seed: Für 'test' gibt es keine zufällige Aufteilung.")

    checkpoint = raw["checkpoint"]
    if not isinstance(checkpoint, str) or not checkpoint.strip() or "\0" in checkpoint:
        raise ValueError("checkpoint: Erwartet wird ein nicht leerer Dateipfad.")

    injection = raw["injection"]
    common_fields = ("method", "layer", "positions")

    check_fields(
        injection,
        "injection",
        common_fields,
        ("value", "bit_index", "value_mode", "seed"),
    )

    method = choice(injection["method"], "injection.method", METHOD_NAMES)
    layer = injection["layer"]

    if not isinstance(layer, str) or not layer.strip():
        raise ValueError("injection.layer: Erwartet wird ein Schichtname, z. B. 'conv1'.")

    value = bit_index = value_mode = injection_seed = None

    # === Aktivierungsinjektion ===
    if method == "activation_overwrite":
        value_mode = choice(
            injection.get("value_mode", "fixed"),
            "injection.value_mode",
            ("fixed", "random"),
        )

        # Fester Injektionswert
        if value_mode == "fixed":
            check_fields(
                injection,
                "injection",
                (*common_fields, "value"),
                ("value_mode",),
            )

            raw_value = injection["value"]

            try:
                value = (
                    float(raw_value)
                    if type(raw_value) in (int, float)
                    else math.nan
                )
            except OverflowError:
                value = math.inf

            if not math.isfinite(value):
                raise ValueError(
                    "injection.value: Erwartet wird eine endliche Zahl."
                )

        # Zufälliger Injektionswert
        else:
            check_fields(
                injection,
                "injection",
                (*common_fields, "value_mode", "seed"),
            )

            injection_seed = injection["seed"]

            if (
                type(injection_seed) is not int
                or not 0 <= injection_seed < 2**64
            ):
                raise ValueError(
                    "injection.seed: Erwartet wird eine Ganzzahl "
                    "von 0 bis 2**64 - 1."
                )

        position_fields = ACTIVATION_FIELDS

    # === Gewichts-Bitflip-Injektion ===
    else:
        check_fields(
            injection,
            "injection",
            (*common_fields, "bit_index"),
        )

        bit_index = injection["bit_index"]

        if type(bit_index) is not int or not 0 <= bit_index < 32:
            raise ValueError(
                "injection.bit_index: Erwartet wird für float32 "
                "eine Ganzzahl von 0 bis 31."
            )

        position_fields = (
            *CONV_WEIGHT_FIELDS,
            *LINEAR_WEIGHT_FIELDS,
        )

    # === Positionsprüfung ===
    positions = injection["positions"]

    if not isinstance(positions, list) or not positions:
        raise ValueError("injection.positions: Erwartet wird eine nicht leere Liste.")

    for index, position in enumerate(positions, start=1):
        position_path = f"injection.positions (Eintrag {index})"
        check_fields(position, position_path, (), position_fields)

        for field, coordinate in position.items():
            if type(coordinate) is not int or coordinate < 0:
                raise ValueError(
                    f"{position_path}.{field}: Erwartet wird eine nicht negative Ganzzahl."
                )

    return ExperimentConfig(
        model,
        project_root / checkpoint,
        dataset,
        seed,
        method,
        layer,
        value,
        bit_index,
        tuple(positions),
        value_mode,
        injection_seed,
    )


def resolve_positions(positions, axis_sizes, layer):
    """Alle Positionen gegen die tatsächliche Ausgabeform der Schicht prüfen."""
    axes = tuple(axis_sizes)
    resolved = []
    for index, position in enumerate(positions, start=1):
        path = f"injection.positions (Eintrag {index})"
        check_fields(position, path, axes)
        for axis, size in axis_sizes.items():
            if not 0 <= position[axis] < size:
                raise ValueError(
                    f"{path}.{axis}: {position[axis]} liegt für '{layer}' "
                    f"außerhalb des gültigen Bereichs 0 bis {size - 1}."
                )
        resolved.append(tuple(position[axis] for axis in axes))
    return resolved
