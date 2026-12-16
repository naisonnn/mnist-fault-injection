"""Gemeinsames Laden und paarweises Auswerten der Referenz- und Fehlermodelle."""

from pathlib import Path
from pickle import UnpicklingError

import torch
from torch.utils.data import DataLoader

from src.fault_injection.experiment_config import suggestion
from src.model.cnn import MNIST_CNN
from src.model.mlp import MNIST_MLP

MODEL_CLASSES = {"cnn": MNIST_CNN, "mlp": MNIST_MLP}
BATCH_SIZE = 1


def load_model(model_name, checkpoint_path, device):
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise ValueError(f"checkpoint: Datei nicht gefunden: {checkpoint_path}")

    model = MODEL_CLASSES[model_name]().to(device)
    try:
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=True
        )
        model.load_state_dict(checkpoint["model_state_dict"])
    except (OSError, EOFError, KeyError, TypeError, RuntimeError, UnpicklingError) as error:
        raise ValueError(
            f"checkpoint: '{checkpoint_path}' passt nicht zu '{model_name}' "
            f"oder konnte nicht geladen werden: {error}"
        ) from error

    return model.eval()


def resolve_layer(model, model_name, layer_name, supported_types):
    layers = {
        name: module
        for name, module in model.named_modules()
        if name
        and isinstance(module, supported_types)
        and not list(module.children())
    }
    if layer_name not in layers:
        hint = suggestion(layer_name, layers)
        raise ValueError(
            f"injection.layer: '{layer_name}' ist für '{model_name}' "
            f"keine unterstützte Schicht.{hint} Erlaubt: {', '.join(layers)}."
        )

    return layers


def predict_number(logits):
    if not torch.isfinite(logits).all().item():
        return None

    return logits.argmax(dim=1).item()


@torch.no_grad()
def evaluate_predictions(model, faulty_forward, dataset, device):
    """Dasselbe Bild jeweils unverändert und mit Injektion klassifizieren."""
    total = len(dataset)
    if total == 0:
        raise ValueError("Der Auswertungsdatensatz ist leer.")

    correct_reference = correct_faulty = 0
    invalid_reference = invalid_faulty = 0
    valid_pairs = changed_predictions = new_errors = 0
    data_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    for count, (images, labels) in enumerate(data_loader, start=1):
        images = images.to(device)
        label = labels.item()

        reference_number = predict_number(model(images))
        faulty_number = predict_number(faulty_forward(images))

        invalid_reference += int(reference_number is None)
        invalid_faulty += int(faulty_number is None)
        correct_reference += int(reference_number == label)
        correct_faulty += int(faulty_number == label)

        if reference_number is not None and faulty_number is not None:
            valid_pairs += 1
            changed_predictions += int(reference_number != faulty_number)

        if reference_number == label:
            new_errors += int(faulty_number != label)

        if count % 1000 == 0:
            print(f"Ausgewertet: {count}/{total}")

    # Ungültige Ausgaben bleiben im Nenner und zählen als nicht korrekt.
    accuracy = correct_reference / total
    faulty_accuracy = correct_faulty / total

    print(f"Datensatzgröße: {total}")
    print(f"Accuracy ohne Injektion: {accuracy:.2%}")
    print(f"Accuracy mit Injektion: {faulty_accuracy:.2%}")
    print(
        f"Genauigkeitsverlust: "
        f"{(accuracy - faulty_accuracy) * 100:.2f} Prozentpunkte"
    )
    print(f"Ungültige Ausgaben ohne/mit Injektion: {invalid_reference}/{invalid_faulty}")
    print(f"Geänderte Vorhersagen bei gültigen Paaren: {changed_predictions}/{valid_pairs}")
    print(f"Neu entstandene Erkennungsfehler (inkl. ungültig): {new_errors}/{correct_reference}")

    return {
        "total": total,
        "accuracy": accuracy,
        "faulty_accuracy": faulty_accuracy,
        "invalid_reference": invalid_reference,
        "invalid_faulty": invalid_faulty,
        "valid_pairs": valid_pairs,
        "changed_predictions": changed_predictions,
        "new_errors": new_errors,
    }
