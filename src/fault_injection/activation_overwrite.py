"""Aktivierungsfehler mit PyTorchFI"""

from dataclasses import dataclass
from pathlib import Path
from pickle import UnpicklingError

import torch
from pytorchfi.core import fault_injection
from torch import nn
from torch.utils.data import DataLoader

from src.fault_injection.experiment_config import suggestion
from src.model.cnn import MNIST_CNN
from src.model.mlp import MNIST_MLP

MODEL_CLASSES = {"cnn": MNIST_CNN, "mlp": MNIST_MLP}
BATCH_INDEX = 0
BATCH_SIZE = 1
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
    model = MODEL_CLASSES[model_name]().to(device)
    modules = dict(model.named_modules())
    allowed_layers = {
        name: module for name, module in modules.items()
        if name and isinstance(module, (nn.Conv2d, nn.Linear)) and not list(module.children())
    }
    if layer_name not in allowed_layers:
        hint = suggestion(layer_name, allowed_layers)
        raise ValueError(
            f"injection.layer: '{layer_name}' ist für '{model_name}' keine unterstützte Schicht."
            f"{hint} Erlaubt: {', '.join(allowed_layers)}."
        )
    layer = allowed_layers[layer_name]
    kind = nn.Conv2d if isinstance(layer, nn.Conv2d) else nn.Linear

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise ValueError(f"checkpoint: Datei nicht gefunden: {checkpoint_path}")
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
    except (OSError, EOFError, KeyError, TypeError, RuntimeError, UnpicklingError) as error:
        raise ValueError(
            f"checkpoint: '{checkpoint_path}' passt nicht zu '{model_name}' "
            f"oder konnte nicht geladen werden: {error}"
        ) from error
    model.eval()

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
    total = len(dataset)
    if total == 0:
        raise ValueError("Der Auswertungsdatensatz ist leer.")

    position = (BATCH_INDEX, *coordinates)
    print(f"\n=== {layer_name} | Position {position} | Zielwert {value:g} ===")
    feature_index = coordinates[0]
    row, column = coordinates[1:] if len(coordinates) == 3 else (None, None)
    # Jeder Aufruf erzeugt ein neues Fehlermodell aus demselben Referenzmodell.
    faulty_model = injector.declare_neuron_fi(
        layer_num=[target.layer_index], batch=[BATCH_INDEX],
        dim1=[feature_index], dim2=[row], dim3=[column], value=[value],
    )

    activations = []

    def record_activation(module, inputs, output):
        activations.append(output.detach().clone())

    # Beim Fehlermodell läuft der Beobachter nach dem Injektions-Hook
    reference_handle = model.get_submodule(layer_name).register_forward_hook(record_activation)
    faulty_handle = faulty_model.get_submodule(layer_name).register_forward_hook(record_activation)

    # batch_size=1: Die Injektion bei batch=[0] trifft jedes ausgewertete Bild.
    data_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    correct_reference = correct_faulty = 0
    invalid_reference = invalid_faulty = 0
    valid_pairs = changed_predictions = new_errors = 0
    verified_injections = unchanged_targets = 0

    try:
        with torch.no_grad():
            for count, (images, labels) in enumerate(data_loader, start=1):
                images = images.to(device)
                label = labels.item()
                # Nur die Aktivierungen des aktuellen Bildes aufbewahren.
                activations.clear()

                reference_logits = model(images)
                injector.reset_current_layer()  # Vor JEDEM Fehlerlauf zurücksetzen.
                faulty_logits = faulty_model(images)

                reference_activation, faulty_activation = activations
                before = reference_activation[position].item()
                after = faulty_activation[position].item()
                different = (reference_activation != faulty_activation) & ~(
                    reference_activation.isnan() & faulty_activation.isnan()
                )
                changed = different.sum().item()
                # Ein Wert, der schon dem Zielwert gleicht, bleibt unverändert.
                # Das ist ein gültiger Sonderfall, aber keine beobachtete Änderung.
                if after == value and changed == int(before != value):
                    verified_injections += int(before != value)
                    unchanged_targets += int(before == value)

                if count == 1:
                    print(f"Erstes Bild: Wert vorher {before}, nachher {after}")
                    print(f"Erstes Bild: geänderte Aktivierungswerte {changed}")

                # NaN/Inf dürfen nicht als gewöhnliche Vorhersage gezählt werden.
                reference_valid = torch.isfinite(reference_logits).all().item()
                faulty_valid = torch.isfinite(faulty_logits).all().item()
                reference_number = faulty_number = None
                if reference_valid:
                    reference_number = reference_logits.argmax(dim=1).item()
                    correct_reference += int(reference_number == label)
                else:
                    invalid_reference += 1

                if faulty_valid:
                    faulty_number = faulty_logits.argmax(dim=1).item()
                    correct_faulty += int(faulty_number == label)
                else:
                    invalid_faulty += 1

                if reference_valid and faulty_valid:
                    valid_pairs += 1
                    changed_predictions += int(reference_number != faulty_number)

                # Unter den sauberen, korrekt erkannten Bildern zählen ungültige
                # Fehlerläufe ebenfalls als neu entstandenes Erkennungsversagen.
                if reference_valid and reference_number == label:
                    new_errors += int(not faulty_valid or faulty_number != label)

                if count % 1000 == 0:
                    print(f"Ausgewertet: {count}/{total}")
    finally:
        reference_handle.remove()
        faulty_handle.remove()
        injector.fi_reset()

    # Ungültige Ausgaben zählen im Nenner der Gesamtgenauigkeit mit.
    accuracy = correct_reference / total
    faulty_accuracy = correct_faulty / total
    passed = verified_injections + unchanged_targets == total
    print(f"Datensatzgröße: {total}")
    print(f"Accuracy ohne Injektion: {accuracy:.2%}")
    print(f"Accuracy mit Injektion: {faulty_accuracy:.2%}")
    print(f"Genauigkeitsverlust: {(accuracy - faulty_accuracy) * 100:.2f} Prozentpunkte")
    print(f"Ungültige Ausgaben ohne/mit Injektion: {invalid_reference}/{invalid_faulty}")
    print(f"Geänderte Vorhersagen bei gültigen Paaren: {changed_predictions}/{valid_pairs}")
    print(f"Neu entstandene Erkennungsfehler (inkl. ungültig): {new_errors}/{correct_reference}")
    print(f"Nachgewiesene Aktivierungsinjektionen: {verified_injections}/{total}")
    if unchanged_targets:
        print(f"Zielwert bereits vorhanden: {unchanged_targets}/{total}")
    print("Injektionstest: " + ("bestanden" if passed else "fehlgeschlagen"))
    return {
        "passed": passed,
        "total": total,
        "accuracy": accuracy,
        "faulty_accuracy": faulty_accuracy,
        "invalid_reference": invalid_reference,
        "invalid_faulty": invalid_faulty,
        "valid_pairs": valid_pairs,
        "changed_predictions": changed_predictions,
        "new_errors": new_errors,
        "verified_injections": verified_injections,
        "unchanged_targets": unchanged_targets,
    }
