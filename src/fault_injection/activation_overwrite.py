"""Aktivierungsfehler mit PyTorchFI"""

import math
import random

from dataclasses import dataclass

import torch
from pytorchfi.core import fault_injection
from torch import nn
from torch.utils.data import DataLoader

from src.fault_injection.evaluation import (
    BATCH_SIZE,
    evaluate_predictions,
    load_model,
    resolve_layer,
)

BATCH_INDEX = 0
IMAGE_SHAPE = (1, 28, 28)

CALIBRATION_BATCH_SIZE = 128    # für Ermittlung des Wertebereichs

@dataclass
class ActivationTarget:
    model: nn.Module
    injector: fault_injection
    layer_name: str
    layer_index: int
    axis_sizes: dict[str, int]
    value: float | None
    device: torch.device
    activation_dtype: torch.dtype       # Datentyp der Aktvierung, bei uns ein float
    min_value: float | None = None      # kleinster beobachteter Aktivierungswert
    max_value: float | None = None      # größter beobachteter Aktivierungswert


def prepare_activation_target(model_name, checkpoint_path, device, layer_name, value):
    """Checkpoint laden und die gewählte Schicht mit einem Dummybild prüfen."""

    model = load_model(model_name, checkpoint_path, device)

    # Unterstützte Schichttypen für Aktivierungsinjektionen
    allowed_layers = resolve_layer(
        model,
        model_name,
        layer_name,
        (nn.Conv2d, nn.Linear, nn.MaxPool2d),
    )

    layer = allowed_layers[layer_name]

    # === Zu untersuchende Schichten festlegen ===
    if isinstance(layer, nn.MaxPool2d):
        # Pooling-Schichten besitzen keine Gewichte.
        # Der Modus "all" ermöglicht deren Erfassung durch PyTorchFI.
        layer_types = ["all"]

        # Alle Schichten ohne weitere Unterschichten erfassen.
        profiled_layers = [
            module
            for module in model.modules()
            if module is not model and not list(module.children())
        ]

    else:
        # Für Faltungs- und lineare Schichten bleibt
        # die bisherige Auswahl nach Schichttyp bestehen.
        kind = nn.Conv2d if isinstance(layer, nn.Conv2d) else nn.Linear
        layer_types = [kind]

        profiled_layers = [
            module
            for module in allowed_layers.values()
            if isinstance(module, kind)
        ]

    # === Ausführungsreihenfolge und Aktivierung erfassen ===
    order = []
    target_outputs = []

    def record_order(module, inputs, output):
        order.append(module)

        if module is layer:
            target_outputs.append(output.detach())

    hooks = [
        module.register_forward_hook(record_order)
        for module in profiled_layers
    ]

    try:
        with torch.no_grad():
            injector = fault_injection(
                model,
                batch_size=BATCH_SIZE,
                input_shape=list(IMAGE_SHAPE),
                layer_types=layer_types,
                use_cuda=device.type == "cuda",
            )
    finally:
        for hook in hooks:
            hook.remove()

    # === PyTorchFI-Schichtindex bestimmen ===
    indices = [
        index
        for index, module in enumerate(order)
        if module is layer
    ]

    if len(indices) != 1:
        raise ValueError(
            f"injection.layer: '{layer_name}' muss "
            "im Forward genau einmal vorkommen."
        )

    layer_index = indices[0]

    # === Datentyp und Zahlenbereich prüfen ===
    activation = target_outputs[0]
    activation_dtype = activation.dtype

    # Bei zufälliger Injektion wird der Wert erst später bestimmt.
    if value is not None:
        max_value = torch.finfo(activation_dtype).max

        if not -max_value <= value <= max_value:
            raise ValueError(
                f"injection.value: {value} liegt außerhalb "
                "des Zahlenbereichs der Schicht."
            )

        value = activation.new_tensor(value).item()

    # === Dimensionen und deren Größen ermitteln ===
    shape = injector.get_layer_shape(layer_index)

    if isinstance(layer, nn.Linear):
        axes = ("neuron",)
    else:
        axes = ("channel", "row", "column")

    if len(shape) != len(axes) + 1:
        raise ValueError(
            f"injection.layer: '{layer_name}' hat eine "
            f"unerwartete Ausgabeform: {tuple(shape)}."
        )

    return ActivationTarget(
        model,
        injector,
        layer_name,
        layer_index,
        dict(zip(axes, shape[1:])),
        value,
        device,
        activation_dtype,
    )


@torch.no_grad()
def measure_activation_range(model, layer_name, dataset, device):
    """Ermittelt den Wertebereich einer Schicht bei fehlerfreien Eingaben."""

    if len(dataset) == 0:
        raise ValueError("Der Kalibrierungsdatensatz ist leer.")

    model.eval()
    layer = model.get_submodule(layer_name)

    # Initiale Grenzen, die durch die beobachteten Werte ersetzt werden.
    min_value = float("inf")
    max_value = float("-inf")

    # === Forward-Hook zur Erfassung der Aktivierungswerte ===
    def record_range(module, inputs, output):
        nonlocal min_value, max_value

        # Kleinsten und größten Wert der aktuellen Schichtausgabe ermitteln.
        batch_min, batch_max = torch.aminmax(output)

        batch_min = batch_min.item()
        batch_max = batch_max.item()

        # Ungültige Aktivierungswerte erkennen.
        if not math.isfinite(batch_min) or not math.isfinite(batch_max):
            raise ValueError(
                f"Schicht '{layer_name}' enthält ungültige Aktivierungswerte."
            )

        # Globale Grenzen gegebenenfalls aktualisieren.
        min_value = min(min_value, batch_min)
        max_value = max(max_value, batch_max)

    handle = layer.register_forward_hook(record_range)

    # === Fehlerfreie Verarbeitung der Kalibrierungsdaten ===
    data_loader = DataLoader(
        dataset,
        batch_size=CALIBRATION_BATCH_SIZE,
        shuffle=False,
    )

    try:
        for images, labels in data_loader:
            images = images.to(device)
            model(images)
    finally:
        handle.remove()

    if not math.isfinite(min_value) or not math.isfinite(max_value):
        raise ValueError(
            f"Für Schicht '{layer_name}' wurden keine Aktivierungen erfasst."
        )

    return min_value, max_value


def sample_activation_value(min_value, max_value, seed):
    """Erzeugt einen reproduzierbaren Zufallswert aus dem Werteintervall."""

    if (
        not math.isfinite(min_value)
        or not math.isfinite(max_value)
        or min_value > max_value
    ):
        raise ValueError("Ungültiges Aktivierungsintervall.")

    generator = random.Random(seed)

    return generator.uniform(min_value, max_value)


def calibrate_activation_target(target, dataset, seed):
    """Ermittelt das Aktivierungsintervall und legt den Zielwert fest."""

    # === Aktivierungsintervall bestimmen ===
    target.min_value, target.max_value = measure_activation_range(
        target.model,
        target.layer_name,
        dataset,
        target.device,
    )

    # === Reproduzierbaren Zufallswert auswählen ===
    sampled_value = sample_activation_value(
        target.min_value,
        target.max_value,
        seed,
    )

    # Zufallswert in den tatsächlichen Aktivierungsdatentyp umwandeln.
    target.value = torch.tensor(
        sampled_value,
        dtype=target.activation_dtype,
    ).item()

    # === Ausgabe ===
    print(f"Kalibrierte Schicht: {target.layer_name}")
    print(f"Minimum: {target.min_value}")
    print(f"Maximum: {target.max_value}")
    print(f"Injektions-Seed: {seed}")
    print(f"Injektionswert: {target.value}")


def evaluate_activation_overwrite(target, dataset, coordinates):
    """Führt einen Versuch mit genau einer Injektionsposition aus."""

    return evaluate_activation_group(
        target,
        dataset,
        (coordinates,),
    )


def evaluate_activation_group(target, dataset, coordinate_group):
    """Führt einen Versuch mit mehreren gleichzeitigen Injektionen aus."""

    model, injector = target.model, target.injector
    layer_name = target.layer_name
    device = target.device
    value = target.value

    if value is None:
        raise ValueError(
            "Der Injektionswert wurde noch nicht festgelegt."
        )

    # === Injektionspositionen vorbereiten ===
    coordinates = tuple(
        tuple(position) for position in coordinate_group
    )

    injection_count = len(coordinates)

    if injection_count == 0:
        raise ValueError("Die Injektionsgruppe ist leer.")

    # Dieselbe Position darf pro Versuch nur einmal vorkommen.
    if len(set(coordinates)) != injection_count:
        raise ValueError(
            "Doppelte Position innerhalb einer Injektionsgruppe."
        )

    # Alle Positionen gegen die tatsächliche Tensorform prüfen.
    axis_sizes = tuple(target.axis_sizes.values())

    for position in coordinates:
        if len(position) != len(axis_sizes):
            raise ValueError(f"Ungültige Dimensionen: {position}")

        if any(
            type(index) is not int or not 0 <= index < size
            for index, size in zip(position, axis_sizes)
        ):
            raise ValueError(f"Ungültige Injektionsposition: {position}")

    # Batch-Index für alle Positionen ergänzen.
    positions = [
        (BATCH_INDEX, *position)
        for position in coordinates
    ]

    print(
        f"\n=== {layer_name} | "
        f"{injection_count} Injektionspositionen | "
        f"Zielwert {value:g} ==="
    )

    # === PyTorchFI-Parameter vorbereiten ===
    dim1 = [position[0] for position in coordinates]

    if len(axis_sizes) == 3:
        # Faltungs- und Pooling-Schichten
        dim2 = [position[1] for position in coordinates]
        dim3 = [position[2] for position in coordinates]
    else:
        # Lineare Schichten
        dim2 = [None] * injection_count
        dim3 = [None] * injection_count

    # === Fehlermodell erstellen ===
    faulty_model = injector.declare_neuron_fi(
        layer_num=[target.layer_index] * injection_count,
        batch=[BATCH_INDEX] * injection_count,
        dim1=dim1,
        dim2=dim2,
        dim3=dim3,
        value=[value] * injection_count,
    )

    # Tensorindizes zum gemeinsamen Auslesen aller Zielpositionen.
    index_tensors = tuple(
        torch.tensor(axis, dtype=torch.long, device=device)
        for axis in zip(*positions)
    )

    # === Aktivierungen aufzeichnen ===
    activations = []

    def record_activation(module, inputs, output):
        activations.append(output.detach().clone())

    reference_handle = (
        model.get_submodule(layer_name)
        .register_forward_hook(record_activation)
    )

    faulty_handle = (
        faulty_model.get_submodule(layer_name)
        .register_forward_hook(record_activation)
    )

    verified_injections = 0
    unchanged_targets = 0
    seen = 0

    # === Fehlerhaften Forward-Pass ausführen und überprüfen ===
    def faulty_forward(images):
        nonlocal verified_injections, unchanged_targets, seen

        injector.reset_current_layer()
        logits = faulty_model(images)

        reference_activation, faulty_activation = activations
        activations.clear()

        # Alle ausgewählten Aktivierungswerte auslesen.
        before = reference_activation[index_tensors]
        after = faulty_activation[index_tensors]

        # Änderungen im gesamten Aktivierungstensor ermitteln.
        different = (
            (reference_activation != faulty_activation)
            & ~(
                reference_activation.isnan()
                & faulty_activation.isnan()
            )
        )

        changed = different.sum().item()

        # Werte, die sich tatsächlich ändern müssten.
        expected_changes = (before != value).sum().item()

        # Prüfen, ob alle Zielpositionen den richtigen Wert besitzen.
        targets_correct = (after == value).all().item()

        # Es dürfen keine weiteren Aktivierungen verändert werden.
        if targets_correct and changed == expected_changes:
            verified_injections += expected_changes
            unchanged_targets += injection_count - expected_changes

        # Beispielausgabe für das erste Bild.
        if seen == 0:
            print(f"Erstes Bild, Beispielwerte vorher: {before[:3].tolist()}")
            print(f"Erstes Bild, Beispielwerte nachher: {after[:3].tolist()}")
            print(f"Geänderte Aktivierungswerte: {changed}")

        seen += 1

        return logits

    # === Gesamten Datensatz auswerten ===
    try:
        metrics = evaluate_predictions(
            model,
            faulty_forward,
            dataset,
            device,
        )
    finally:
        reference_handle.remove()
        faulty_handle.remove()
        injector.fi_reset()

    # === Injektionsstatistik ===
    total_attempts = metrics["total"] * injection_count

    passed = (
        verified_injections + unchanged_targets == total_attempts
    )

    print(
        f"Nachgewiesene Aktivierungsinjektionen: "
        f"{verified_injections}/{total_attempts}"
    )

    print(
        f"Zielwert bereits vorhanden: "
        f"{unchanged_targets}/{total_attempts}"
    )

    print(
        "Injektionstest: "
        + ("bestanden" if passed else "fehlgeschlagen")
    )

    return {
        **metrics,
        "passed": passed,
        "injections_attempted": total_attempts,
        "verified_injections": verified_injections,
        "unchanged_targets": unchanged_targets,
    }
