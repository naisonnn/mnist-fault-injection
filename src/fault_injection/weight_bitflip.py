"""Ein Float32-Gewicht pro Versuch ändern, bevor die Inferenz beginnt."""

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
    """Referenzmodell kopieren und ein Bit im gewählten Gewicht kippen."""
    faulty_model = deepcopy(target.model)

    original_weight = target.model.get_submodule(target.layer_name).weight
    faulty_weight = faulty_model.get_submodule(target.layer_name).weight

    original_bits = original_weight.detach().view(torch.int32)
    faulty_bits = faulty_weight.detach().view(torch.int32)

    before = original_bits[coordinates].item() & UINT32_MASK
    mask = 1 << target.bit_index
    flipped = before ^ mask

    # Dasselbe Bitmuster als vorzeichenbehafteten Int32-Wert speichern.
    encoded = flipped if flipped < (1 << 31) else flipped - (1 << 32)
    faulty_bits[coordinates] = encoded

    after = faulty_bits[coordinates].item() & UINT32_MASK
    changed_weights = (original_bits != faulty_bits).sum().item()
    passed = (before ^ after) == mask and changed_weights == 1

    return faulty_model, before, after, passed


def evaluate_weight_bitflip(target, dataset, coordinates):
    faulty_model, before, after, passed = apply_weight_bitflip(target, coordinates)

    print(f"\n=== {target.layer_name} | Gewicht {coordinates} | Bit {target.bit_index} ===")
    print(f"Bitmuster: 0x{before:08x} → 0x{after:08x}")

    metrics = evaluate_predictions(target.model, faulty_model, dataset, target.device)
    print("Injektionstest: " + ("bestanden" if passed else "fehlgeschlagen"))

    return {
        **metrics,
        "passed": passed,
        "injections_attempted": 1,
        "verified_injections": int(passed),
        "unchanged_targets": 0,
        "weight_bits_before": f"0x{before:08x}",
        "weight_bits_after": f"0x{after:08x}",
    }
