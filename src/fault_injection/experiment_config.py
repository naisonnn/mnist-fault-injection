"""JSON-Konfiguration lesen und prüfen, ohne PyTorch oder MNIST zu laden."""

import json
import math
import random
from dataclasses import dataclass
from difflib import get_close_matches
from pathlib import Path

MODEL_NAMES = ("cnn", "mlp")
METHOD_NAMES = ("activation_overwrite", "weight_bitflip")
ACTIVATION_FIELDS = ("channel", "row", "column", "neuron")
CONV_WEIGHT_FIELDS = ("out_channel", "in_channel", "kernel_row", "kernel_column")
LINEAR_WEIGHT_FIELDS = ("out_feature", "in_feature")
POSITION_KEYS = (
    "positions",
    "position_groups",
    "random_positions",
)


@dataclass(frozen=True)
class RandomPositionConfig:
    seed: int
    single_trials: int | None = None
    group_sizes: tuple[int, ...] = ()


@dataclass(frozen=True)
class RandomBitConfig:
    seed: int
    min_bit: int
    max_bit: int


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
    position_groups: tuple[tuple[dict[str, int], ...], ...] | None = None
    value_mode: str | None = None
    injection_seed: int | None = None
    random_positions: RandomPositionConfig | None = None
    random_bit: RandomBitConfig | None = None


def suggestion(value, allowed):
    match = get_close_matches(value, allowed, n=1)
    return f" Meintest du '{match[0]}'?" if match else ""


def check_fields(obj, path, required, optional=()):
    if not isinstance(obj, dict):
        raise ValueError(f"{path}: Erwartet wird ein JSON-Objekt.")
    allowed = (*required, *optional)
    for key in obj:
        if key in ("batch", "batch_index", "batch_size"):
            raise ValueError(f"{path}.{key}: Der Batch ist fest (jedes Bild erhält dieselbe Injektion).")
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


def read_random_position_config(raw):
    """Liest und überprüft die zufällige Positionsauswahl."""

    path = "injection.random_positions"

    check_fields(
        raw,
        path,
        ("seed",),
        ("single_trials", "group_sizes"),
    )

    # === Seed überprüfen ===
    seed = raw["seed"]

    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError(
            f"{path}.seed: Erwartet wird eine Ganzzahl "
            "von 0 bis 2**64 - 1."
        )

    # Genau einer der beiden Auswahlmodi muss angegeben werden.
    if ("single_trials" in raw) == ("group_sizes" in raw):
        raise ValueError(
            f"{path}: Genau eines der Felder "
            "single_trials oder group_sizes ist erforderlich."
        )

    # === Zufällige Einzelversuche ===
    if "single_trials" in raw:
        count = raw["single_trials"]

        if type(count) is not int or count < 1:
            raise ValueError(
                f"{path}.single_trials: Erwartet wird "
                "eine positive Ganzzahl."
            )

        return RandomPositionConfig(
            seed=seed,
            single_trials=count,
        )

    # === Zufällige Positionsgruppen ===
    sizes = raw["group_sizes"]

    if (
        not isinstance(sizes, list)
        or not sizes
        or any(
            type(size) is not int or size < 1
            for size in sizes
        )
    ):
        raise ValueError(
            f"{path}.group_sizes: Erwartet wird eine "
            "nicht leere Liste positiver Ganzzahlen."
        )

    # Die Injektionsanzahl muss von Versuch zu Versuch steigen.
    if any(
        first >= second
        for first, second in zip(sizes, sizes[1:])
    ):
        raise ValueError(
            f"{path}.group_sizes: Die Anzahlen müssen "
            "streng aufsteigend sein."
        )

    return RandomPositionConfig(
        seed=seed,
        group_sizes=tuple(sizes),
    )


def read_random_bit_config(raw):
    """Liest und überprüft die zufällige Bitposition."""

    path = "injection.random_bit"

    check_fields(
        raw,
        path,
        ("seed", "min_bit", "max_bit"),
    )

    # === Seed überprüfen ===
    seed = raw["seed"]

    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError(
            f"{path}.seed: Erwartet wird eine Ganzzahl "
            "von 0 bis 2**64 - 1."
        )

    # === Bitbereich überprüfen ===
    for field in ("min_bit", "max_bit"):
        bit = raw[field]

        if type(bit) is not int or not 0 <= bit <= 31:
            raise ValueError(
                f"{path}.{field}: Erwartet wird eine "
                "Ganzzahl von 0 bis 31 (Float32)."
            )

    min_bit = raw["min_bit"]
    max_bit = raw["max_bit"]

    if min_bit > max_bit:
        raise ValueError(
            f"{path}: min_bit darf nicht größer "
            "als max_bit sein."
        )

    return RandomBitConfig(
        seed=seed,
        min_bit=min_bit,
        max_bit=max_bit,
    )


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
            raise ValueError(
                "split_seed: Für 'validation' ist eine Ganzzahl "
                "von 0 bis 2**64 - 1 erforderlich."
            )
    elif "split_seed" in raw:
        raise ValueError(
            "split_seed: Für 'test' gibt es keine zufällige Aufteilung."
        )

    checkpoint = raw["checkpoint"]
    if not isinstance(checkpoint, str) or not checkpoint.strip() or "\0" in checkpoint:
        raise ValueError(
            "checkpoint: Erwartet wird ein nicht leerer Dateipfad."
        )

    injection = raw["injection"]
    common_fields = ("method", "layer")

    check_fields(
        injection,
        "injection",
        common_fields,
        (
            *POSITION_KEYS,
            "value",
            "bit_index",
            "random_bit",
            "value_mode",
            "seed",
        ),
    )

    method = choice(injection["method"], "injection.method", METHOD_NAMES)
    layer = injection["layer"]

    if not isinstance(layer, str) or not layer.strip():
        raise ValueError("injection.layer: Erwartet wird ein Schichtname, "
                         "z. B. 'conv1'.")

   # === Positionsmodus bestimmen ===
    selected_keys = [
        key
        for key in POSITION_KEYS
        if key in injection
    ]

    if len(selected_keys) != 1:
        raise ValueError(
            "injection: Genau eines der Felder 'positions', "
            "'position_groups' oder 'random_positions' "
            "ist erforderlich."
        )

    position_key = selected_keys[0]

    # Das ausgewählte Positionsfeld wird zum Pflichtfeld.
    common_fields = (*common_fields, position_key)

    value = bit_index = value_mode = injection_seed = random_bit = None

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
        # Genau einer der beiden Bitmodi muss gewählt werden.
        if ("bit_index" in injection) == ("random_bit" in injection):
            raise ValueError(
                "injection: Genau eines der Felder 'bit_index' "
                "oder 'random_bit' ist erforderlich."
            )

        # === Feste Bitposition ===
        if "bit_index" in injection:
            check_fields(
                injection,
                "injection",
                (*common_fields, "bit_index"),
            )

            bit_index = injection["bit_index"]

            if type(bit_index) is not int or not 0 <= bit_index <= 31:
                raise ValueError(
                    "injection.bit_index: Erwartet wird für Float32 "
                    "eine Ganzzahl von 0 bis 31."
                )

        # === Zufällige Bitposition ===
        else:
            check_fields(
                injection,
                "injection",
                (*common_fields, "random_bit"),
            )

            random_bit = read_random_bit_config(
                injection["random_bit"]
            )

            # Reproduzierbaren Zufallsgenerator erstellen.
            generator = random.Random(random_bit.seed)

            # Ein Bit aus dem angegebenen Intervall auswählen.
            bit_index = generator.randint(
                random_bit.min_bit,
                random_bit.max_bit,
            )

        position_fields = (
            *CONV_WEIGHT_FIELDS,
            *LINEAR_WEIGHT_FIELDS,
        )

    # === Injektionspositionen einlesen ===
    positions = ()
    position_groups = None
    random_positions = None

    if position_key == "positions":
        positions = validate_position_list(
            injection["positions"],
            position_fields,
            "injection.positions",
        )

    elif position_key == "position_groups":
        groups = injection["position_groups"]

        if not isinstance(groups, list) or not groups:
            raise ValueError(
                "injection.position_groups: Erwartet wird "
                "eine nicht leere Liste."
            )

        position_groups = tuple(
            validate_position_list(
                group,
                position_fields,
                f"injection.position_groups (Gruppe {index})",
            )
            for index, group in enumerate(groups, start=1)
        )

    else:
        random_positions = read_random_position_config(
            injection["random_positions"]
        )

    return ExperimentConfig(
        model=model,
        checkpoint=project_root / checkpoint,
        dataset=dataset,
        split_seed=seed,
        method=method,
        layer=layer,
        value=value,
        bit_index=bit_index,
        positions=positions,
        position_groups=position_groups,
        value_mode=value_mode,
        injection_seed=injection_seed,
        random_positions=random_positions,
        random_bit=random_bit,
    )


def validate_position_list(positions, position_fields, path):
    """Überprüft den Aufbau einer Liste von Injektionspositionen."""

    if not isinstance(positions, list) or not positions:
        raise ValueError(
            f"{path}: Erwartet wird eine nicht leere Liste."
        )

    for index, position in enumerate(positions, start=1):
        position_path = f"{path} (Eintrag {index})"

        check_fields(
            position,
            position_path,
            (),
            position_fields,
        )

        for field, coordinate in position.items():
            if type(coordinate) is not int or coordinate < 0:
                raise ValueError(
                    f"{position_path}.{field}: Erwartet wird "
                    "eine nicht negative Ganzzahl."
                )

    return tuple(positions)


def resolve_positions(positions, axis_sizes, layer, position_path="injection.positions"):
    """Alle Positionen gegen die tatsächliche Ausgabeform der Schicht prüfen."""
    axes = tuple(axis_sizes)
    resolved = []
    for index, position in enumerate(positions, start=1):
        path = f"{position_path} (Eintrag {index})"
        check_fields(position, path, axes)
        for axis, size in axis_sizes.items():
            if not 0 <= position[axis] < size:
                raise ValueError(
                    f"{path}.{axis}: {position[axis]} liegt für '{layer}' "
                    f"außerhalb des gültigen Bereichs 0 bis {size - 1}."
                )
        resolved.append(tuple(position[axis] for axis in axes))
    return resolved


def unravel_position(flat_index, axis_sizes):
    """Wandelt einen flachen Index in Tensor-Koordinaten um."""
    # entspricht Gegenoperation zu Flatten

    coordinates = []

    for size in reversed(tuple(axis_sizes.values())):
        flat_index, coordinate = divmod(
            flat_index,
            size,
        )

        coordinates.append(coordinate)

    return tuple(reversed(coordinates))


def resolve_random_trials(spec, axis_sizes, layer):
    """Erzeugt reproduzierbare zufällige Injektionsversuche."""

    # === Anzahl verfügbarer Positionen bestimmen ===
    capacity = math.prod(axis_sizes.values())

    # === Benötigte Anzahl zufälliger Positionen ermitteln ===
    if spec.single_trials is not None:
        count = spec.single_trials
        field = "single_trials"

    else:
        count = max(spec.group_sizes)
        field = "group_sizes"

    # Es dürfen nicht mehr Positionen benötigt werden,
    # als die Schicht tatsächlich besitzt.
    if count > capacity:
        raise ValueError(
            f"injection.random_positions.{field}: "
            f"{count} Positionen angefordert, "
            f"für {layer!r} sind nur {capacity} verfügbar."
        )

    # === Zufällige Positionen ohne Wiederholung auswählen ===
    generator = random.Random(spec.seed)

    indices = generator.sample(
        range(capacity),
        count,
    )

    # Flache Indizes in die tatsächlichen Koordinaten umwandeln.
    positions = [
        unravel_position(index, axis_sizes)
        for index in indices
    ]

    # === Unabhängige Einzelversuche ===
    if spec.single_trials is not None:
        return [
            (position,)
            for position in positions
        ]

    # === Verschachtelte Mehrfachinjektionen ===
    return [
        tuple(positions[:size])
        for size in spec.group_sizes
    ]


def resolve_trials(config, axis_sizes):
    """Erstellt unabhängige Versuche aus den konfigurierten Positionen."""

    # === Zufällige Injektionspositionen ===
    if config.random_positions is not None:
        return resolve_random_trials(
            config.random_positions,
            axis_sizes,
            config.layer,
        )

    # === Bisherige Einzelpositionen ===
    if config.position_groups is None:
        resolved = resolve_positions(
            config.positions,
            axis_sizes,
            config.layer,
        )

        # Jede Einzelposition wird zu einer Gruppe der Größe 1.
        return [
            (position,)
            for position in resolved
        ]

    # === Mehrere gleichzeitige Injektionspositionen ===
    trials = []

    for index, group in enumerate(config.position_groups, start=1):
        path = f"injection.position_groups (Gruppe {index})"

        resolved = resolve_positions(
            group,
            axis_sizes,
            config.layer,
            path,
        )

        if len(set(resolved)) != len(resolved):
            raise ValueError(
                f"{path}: Doppelte Position innerhalb "
                "einer Injektionsgruppe."
            )

        trials.append(tuple(resolved))

    return trials
