"""Aktivierungsfehler mit PyTorchFI"""

from dataclasses import dataclass

import torch
from pytorchfi.core import fault_injection
from torch import nn

from src.fault_injection.evaluation import (
    BATCH_SIZE,
    evaluate_predictions,
    load_model,
    resolve_layer,
)

BATCH_INDEX = 0
IMAGE_SHAPE = (1, 28, 28)

@dataclass
class ActivationTarget:
    model: nn.Module
    injector: fault_injection
    layer_name: str
    layer_index: int
    axis_sizes: dict[str, int]
    value: float
    device: torch.device


def prepare_activation_target(model_name, checkpoint_path, device, layer_name, value):
    """Checkpoint laden und die gewählte Schicht einmal mit einem Dummybild prüfen."""
    model = load_model(model_name, checkpoint_path, device)
    allowed_layers = resolve_layer(model, model_name, layer_name, (nn.Conv2d, nn.Linear))
    layer = allowed_layers[layer_name]
    kind = nn.Conv2d if isinstance(layer, nn.Conv2d) else nn.Linear

    # Float32 kann z. B. 0.1 nur gerundet speichern. Mit dem gespeicherten
    # Wert vergleichen, damit ein korrektes Überschreiben als solches zählt.
    if not -torch.finfo(layer.weight.dtype).max <= value <= torch.finfo(layer.weight.dtype).max:
        raise ValueError(f"injection.value: {value} liegt außerhalb des Zahlenbereichs der Schicht.")
    value = layer.weight.new_tensor(value).item()

    # PyTorchFI nummeriert nur Schichten des ausgewählten Typs, in der
    # Reihenfolge des Forward-Passes. Die Namen kommen dagegen aus dem Modell.
    order = []

    def record_order(module, _inputs, _output):
        order.append(module)

    hooks = [
        module.register_forward_hook(record_order)
        for module in allowed_layers.values() if isinstance(module, kind)
    ]
    try:
        with torch.no_grad():
            injector = fault_injection(
                model, batch_size=BATCH_SIZE, input_shape=list(IMAGE_SHAPE),
                layer_types=[kind], use_cuda=device.type == "cuda",
            )
    finally:
        for hook in hooks:
            hook.remove()

    indices = [index for index, module in enumerate(order) if module is layer]
    if len(indices) != 1:
        raise ValueError(f"injection.layer: '{layer_name}' muss im Forward genau einmal vorkommen.")
    layer_index = indices[0]
    shape = injector.get_layer_shape(layer_index)
    axes = ("channel", "row", "column") if kind is nn.Conv2d else ("neuron",)
    if len(shape) != len(axes) + 1:
        raise ValueError(f"injection.layer: '{layer_name}' hat eine unerwartete Ausgabeform: {tuple(shape)}.")
    return ActivationTarget(model, injector, layer_name, layer_index, dict(zip(axes, shape[1:])), value, device)


def evaluate_activation_overwrite(target, dataset, coordinates):
    """Einen Versuch ausführen: dieselben Koordinaten für jedes Bild."""
    model, injector = target.model, target.injector
    layer_name, device, value = target.layer_name, target.device, target.value

    position = (BATCH_INDEX, *coordinates)
    print(f"\n=== {layer_name} | Position {position} | Zielwert {value:g} ===")

    feature_index = coordinates[0]
    row, column = coordinates[1:] if len(coordinates) == 3 else (None, None)
    faulty_model = injector.declare_neuron_fi(
        layer_num=[target.layer_index],
        batch=[BATCH_INDEX],
        dim1=[feature_index],
        dim2=[row],
        dim3=[column],
        value=[value],
    )

    activations = []

    def record_activation(module, inputs, output):
        activations.append(output.detach().clone())

    reference_handle = model.get_submodule(layer_name).register_forward_hook(
        record_activation
    )
    faulty_handle = faulty_model.get_submodule(layer_name).register_forward_hook(
        record_activation
    )

    verified_injections = unchanged_targets = seen = 0

    def faulty_forward(images):
        nonlocal verified_injections, unchanged_targets, seen

        injector.reset_current_layer()
        logits = faulty_model(images)

        reference_activation, faulty_activation = activations
        activations.clear()

        before = reference_activation[position].item()
        after = faulty_activation[position].item()

        # Zwei NaNs an derselben Stelle gelten hier nicht als Änderung.
        different = (reference_activation != faulty_activation) & ~(
            reference_activation.isnan() & faulty_activation.isnan()
        )
        changed = different.sum().item()

        # Wenn der Zielwert schon vorhanden war, erwarten wir keine Änderung.
        if after == value and changed == int(before != value):
            verified_injections += int(before != value)
            unchanged_targets += int(before == value)

        if seen == 0:
            print(f"Erstes Bild: Wert vorher {before}, nachher {after}")
            print(f"Erstes Bild: geänderte Aktivierungswerte {changed}")
        seen += 1

        return logits

    try:
        metrics = evaluate_predictions(model, faulty_forward, dataset, device)
    finally:
        reference_handle.remove()
        faulty_handle.remove()
        injector.fi_reset()

    total = metrics["total"]
    passed = verified_injections + unchanged_targets == total

    print(f"Nachgewiesene Aktivierungsinjektionen: {verified_injections}/{total}")
    if unchanged_targets:
        print(f"Zielwert bereits vorhanden: {unchanged_targets}/{total}")
    print("Injektionstest: " + ("bestanden" if passed else "fehlgeschlagen"))

    return {
        **metrics,
        "passed": passed,
        "injections_attempted": total,
        "verified_injections": verified_injections,
        "unchanged_targets": unchanged_targets,
    }
