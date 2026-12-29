"""Float32-Gewichts-Bitflips vor der Inferenz durchführen."""

import json
from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn

from src.fault_injection.evaluation import (
    evaluate_predictions,
    load_model,
    resolve_layer,
)

UINT32_MASK = (1 << 32) - 1


@dataclass(frozen=True)
class WeightTarget:
    model: nn.Module
    layer_name: str
    axis_sizes: dict[str, int]
    device: torch.device
    bit_index: int


def prepare_weight_target(model_name, checkpoint_path, device, layer_name, bit_index):
    """Form des Gewichtstensors auslesen."""
    model = load_model(model_name, checkpoint_path, device)
    layers = resolve_layer(model, model_name, layer_name, (nn.Conv2d, nn.Linear))
    layer = layers[layer_name]

    if layer.weight.dtype != torch.float32:
        raise ValueError(
            f"injection.layer: '{layer_name}' benötigt für Bitflips Float32-Gewichte."
        )

    if isinstance(layer, nn.Conv2d):
        axes = ("out_channel", "in_channel", "kernel_row", "kernel_column")
    else:
        axes = ("out_feature", "in_feature")

    axis_sizes = dict(zip(axes, layer.weight.shape))
    return WeightTarget(model, layer_name, axis_sizes, device, bit_index)


def apply_weight_bitflip(target, coordinates):
    """Kippt ein Bit an genau einer Gewichtsposition."""

    faulty_model, before, after, passed = apply_weight_bitflip_group(
        target,
        (coordinates,),
    )

    return faulty_model, before[0], after[0], passed


def apply_weight_bitflip_group(target, coordinate_group):
    """Kippt dasselbe Bit in mehreren Gewichten einer Schicht."""

    # === Injektionspositionen vorbereiten ===
    coordinates = tuple(
        tuple(position) for position in coordinate_group
    )

    injection_count = len(coordinates)

    if injection_count == 0:
        raise ValueError("Die Injektionsgruppe ist leer.")

    if len(set(coordinates)) != injection_count:
        raise ValueError(
            "Doppelte Position innerhalb einer Injektionsgruppe."
        )

    # === Positionen gegen die Tensorform prüfen ===
    axis_sizes = tuple(target.axis_sizes.values())

    for position in coordinates:
        if len(position) != len(axis_sizes):
            raise ValueError(f"Ungültige Dimensionen: {position}")

        if any(
            type(index) is not int or not 0 <= index < size
            for index, size in zip(position, axis_sizes)
        ):
            raise ValueError(
                f"Ungültige Injektionsposition: {position}"
            )

    # === Fehlermodell erstellen ===
    faulty_model = deepcopy(target.model)

    original_bits = (
        target.model
        .get_submodule(target.layer_name)
        .weight.detach()
        .view(torch.int32)
    )

    faulty_bits = (
        faulty_model
        .get_submodule(target.layer_name)
        .weight.detach()
        .view(torch.int32)
    )

    # === Tensorindizes vorbereiten ===
    index_tensors = tuple(
        torch.tensor(
            axis,
            dtype=torch.long,
            device=target.device,
        )
        for axis in zip(*coordinates)
    )

    # === Bitmaske erstellen ===
    mask = 1 << target.bit_index

    # Bit 31 benötigt eine vorzeichenbehaftete Int32-Darstellung.
    signed_mask = (
        mask
        if mask < (1 << 31)
        else mask - (1 << 32)
    )

    # === Bitflips durchführen ===
    original_selected = original_bits[index_tensors]

    faulty_bits[index_tensors] = torch.bitwise_xor(
        original_selected,
        signed_mask,
    )

    # === Bitmuster vor und nach der Injektion erfassen ===
    before = [
        value & UINT32_MASK
        for value in original_selected.tolist()
    ]

    after = [
        value & UINT32_MASK
        for value in faulty_bits[index_tensors].tolist()
    ]

    # === Injektionen überprüfen ===

    # Wurde an jeder Position genau das gewünschte Bit gekippt?
    correct_bits = all(
        (original ^ modified) == mask
        for original, modified in zip(before, after)
    )

    # Wurden ausschließlich die vorgesehenen Gewichte verändert?
    changed_weights = (
        original_bits != faulty_bits
    ).sum().item()

    passed = (
        correct_bits
        and changed_weights == injection_count
    )

    return faulty_model, before, after, passed


def evaluate_weight_bitflip(target, dataset, coordinates):
    """Wertet einen einzelnen Gewichts-Bitflip aus."""

    return evaluate_weight_bitflip_group(
        target,
        dataset,
        (coordinates,),
    )


def evaluate_weight_bitflip_group(target, dataset, coordinate_group):
    """Wertet mehrere gleichzeitige Gewichts-Bitflips aus."""

    # === Fehlermodell erstellen ===
    faulty_model, before, after, passed = (
        apply_weight_bitflip_group(
            target,
            coordinate_group,
        )
    )

    injection_count = len(before)

    # Bitmuster für Ausgabe und CSV formatieren.
    before_hex = [
        f"0x{value:08x}" for value in before
    ]

    after_hex = [
        f"0x{value:08x}" for value in after
    ]

    print(
        f"\n=== {target.layer_name} | "
        f"{injection_count} Gewichts-Bitflips | "
        f"Bit {target.bit_index} ==="
    )

    # Beispielhaft die ersten drei Veränderungen ausgeben.
    for original, modified in zip(
        before_hex[:3],
        after_hex[:3],
    ):
        print(f"Bitmuster: {original} → {modified}")

    # === Klassifikationsgenauigkeit untersuchen ===
    metrics = evaluate_predictions(
        target.model,
        faulty_model,
        dataset,
        target.device,
    )

    print(
        "Injektionstest: "
        + ("bestanden" if passed else "fehlgeschlagen")
    )

    # === Ergebnisse zurückgeben ===
    return {
        **metrics,
        "passed": passed,
        "injections_attempted": injection_count,
        "verified_injections": (
            injection_count if passed else 0
        ),
        "unchanged_targets": 0,
        "weight_bits_before": (
            before_hex[0]
            if injection_count == 1
            else json.dumps(before_hex)
        ),
        "weight_bits_after": (
            after_hex[0]
            if injection_count == 1
            else json.dumps(after_hex)
        ),
    }
