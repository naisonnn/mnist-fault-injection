# Diese Datei ist eine Erweiterung der Gewichtsinjektion. 
# Hier soll in jedes Gewicht eines Modells einmal injiziert werden und dann die accuracy berechnet werden.
# Exportiert wird dann eine .csv Datei welche eine Liste der genauen Koordinaten des Gewichts und deren resultierende accuracy speichert
# Das Ausführen könnte eine Weile dauern bzw. mehr Rechenleistung brauchen,
# da jedes Gewicht einmal injiziert wird und pro Gewicht (circa 9000 bei unserem CNN) Inferenz mit 10 000 Testbildern berechnet wird
# Aufruf: weight_bitflip_sweep_injection.py --model "cnn" (oder "mlp")

from pathlib import Path
import argparse
import random
import struct
import itertools
import pandas as pd
from torch.utils.data import DataLoader

# NN
import torch
from torch import nn
from pytorchfi.core import fault_injection

# lokale Module
from src.model.cnn import MNIST_CNN
from src.model.mlp import MNIST_MLP
from src.data.mnist import load_mnist

MODEL_CONFIGS = {
    "cnn": (MNIST_CNN, "mnist_baseline.pt", [nn.Conv2d, nn.Linear]),
    "mlp": (MNIST_MLP, "mnist_mlp_baseline.pt", [nn.Linear]),
}

# Diese Klasse definiert eine Funktion flip_bits, welche dazu genutzt wird, die Gewichte unseres CNNs mit bit flips zu manipulieren.
# flip_bits wird dabei an die PyTorchFI api gegeben als Funktion die zur Injektion benutzt wird.
# flip_bits wird dann für jede angegebene Injektion (Siehe pfi_model_2.declare_weight_fi Aufruf), aufgerufen.
# Alle anderen Methoden der Klasse sind Hilfsmethoden.
class bitflip(fault_injection):
    def __init__(self, model, batch_size, **kwargs):
        super().__init__(model, batch_size, **kwargs)

    # ARGUMENTE:
    # weight ist kompletter Gewichtstensor (alle Filter der gewählten Schicht): [k, c, kH, kW]
    # index ist ein tupel mit den Koordinaten des zu verändernden Wertes (k, c, kH, kW)
    # k... index des Filters, c... channel index, kH... Kernelhöhe, kW... Kernelwidth
    # RÜCKGABE:
    # gibt den neuen Wert welcher an der festgelegten Stelle gesetzt werden soll
    def flip_bits(self, weight, index):
        orig = weight[index].item()
        injected = self.flip_bit_30(orig)
        return injected

    def float_to_bits(self, float):
        [i] = struct.unpack("<I", struct.pack("<f", float))
        return f"{i:032b}"

    def flip_random_bit_in_exponent(self, float):
        flip_offset = 23
        flip_index = random.randint(0, 7)
        # flip_offset + flip_index geben einen index zwischen 23-30, was die Bits des Exponenten in einem float32 sind (VEM)
        bit_index = flip_offset + flip_index
        as_int = struct.unpack("<I", struct.pack("<f", float))[0]
        print("flipping bit at position: " + str(bit_index) + "\n")
        as_int ^= (1 << bit_index)
        return struct.unpack("<f", struct.pack("<I", as_int))[0]
    
    def flip_random_bit(self, float):
        flip_index = random.randint(0, 31)
        as_int = struct.unpack("<I", struct.pack("<f", float))[0]
        print("flipping bit at position: " + str(flip_index) + "\n")
        as_int ^= (1 << flip_index)
        return struct.unpack("<f", struct.pack("<I", as_int))[0]
    
    def flip_sign(self, float):
        as_int = struct.unpack("<I", struct.pack("<f", float))[0]
        as_int ^= (1 << 31)
        return struct.unpack("<f", struct.pack("<I", as_int))[0]

    # Bit 30 richtet am meisten Schaden an, da es das höchste Bit des Exponenten bei float32 in VEM Darstellung ist.
    # Der Wert des floats ergibt sich aus V (Bit 31) E (Bits 23-30) M (Bits 0-22) wie folgt:
    # wert = (-1)^V * (1 + M/2^23) * 2^(E - 127)
    # Somit ist das Drehen des Bits gleichzusetzen wie wenn man die Zahl mit 2^128 multiplizieren würde, (wenn es vorher 0 war)
    # oder sie mit 2^128 zu dividieren (wenn es vorher 1 war).
    def flip_bit_30(self, float):
        as_int = struct.unpack("<I", struct.pack("<f", float))[0]
        as_int ^= (1 << 30)
        return struct.unpack("<f", struct.pack("<I", as_int))[0]

# Hilfsfunktion, damit evaluate_fast() genutzt werden kann
# wird genutzt, damit der DataLoader nur einmal alles laden muss und das evaluate nicht immer das dataset neu laden muss
def load_as_tensors(dataset, device):
    loader = DataLoader(dataset, batch_size=len(dataset))
    images, labels = next(iter(loader))
    return images.to(device), labels.to(device)

@torch.inference_mode()
def evaluate_fast(model, images, labels, batch_size=5000):
    model.eval()
    correct = 0
    invalid = 0
    for i in range(0, len(images), batch_size):
        x = images[i:i + batch_size]
        y = labels[i:i + batch_size]
        pred = model(x)
        valid = torch.isfinite(pred).all(dim=1)
        invalid += (~valid).sum().item() # zählt alle Vorhersagen wo mind. ein logit inf/-inf oder NaN ist
        correct += (pred[valid].argmax(1) == y[valid]).sum().item()
    return correct / len(images), invalid 

def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    parser = argparse.ArgumentParser(description="Testet eine Gewichtsinjektion.")
    parser.add_argument("--model", choices=("cnn", "mlp"), default="cnn")
    args = parser.parse_args()
    selected_model = args.model
    model_class, checkpoint_name, layer_types = MODEL_CONFIGS[selected_model]

    # === Modell aus gespeichertem Checkpoint laden ===
    project_root = Path(__file__).resolve().parents[2]
    checkpoint_path = (
        project_root / "checkpoints" / checkpoint_name
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    model = model_class().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()  

    # Testdatensatz laden
    dataset = load_mnist(train=False)
    images, labels = load_as_tensors(dataset, device) # schonmal als Tensoren laden, damit das nicht immer in evaluate gemacht werden muss

    # === eigene Klasse, welche von injector erbt benutzen ===
    pfi_model_2 = bitflip(
                    model, # Das geladene Modell
                    batch_size=1,
                    input_shape=[1, 28, 28], # Keine Batchdimension -> Graustufenbild mit 28 x 28 px
                    layer_types=layer_types, # Faltungsschichten als möglche Injektionspunkte auswählen
                    use_cuda=device.type == "cuda", # Zum Modell passendes Gerät wählen  
                )

    rows = []
    injection_count = 0
    for layer_idx in range(pfi_model_2.get_total_layers()): # alle layer durchgehen des Modells
        shape = pfi_model_2.get_weights_size(layer_idx) # shape des layers bekommen
        for idx in itertools.product(*[range(s) for s in shape]): # Kreuzprodukt über den Tensor, damit jede Position durchgegangen werden kann
            # idx = (k, dim1, dim2, dim3) bei Conv2d
            # k    -> Index des Filters
            # dim1 -> Dimension des Channels (0 bei uns da Graustufen)
            # dim2 -> Kernelhöhe des Filters
            # dim3 -> Kernelbreite des Filters

            # idx = (k, dim1) bei Linear
            # k    -> Index des Ausgangsneurons
            # dim1 -> Index des Eingangsneurons

            # bei nn.Linear muss für dim2/dim3 None übergeben werden, aber idx hat nur zwei statt vier Einträge
            k    = idx[0]
            dim1 = idx[1]
            dim2 = idx[2] if len(idx) > 2 else None
            dim3 = idx[3] if len(idx) > 3 else None

            # Injektion festlegen
            faulty_model = pfi_model_2.declare_weight_fi(
                                        function=pfi_model_2.flip_bits, # eigene Funktion festlegen
                                        layer_num=[layer_idx], # index des Layers in den injiziert wird (also welche Conv2 Schicht)
                                        k=[k], # index des Filters im Layers
                                        dim1=[dim1], # dimension des channels (wir haben nur einen, da Graustufen anstatt rgb, deshalb nur Liste mit Nullen)
                                        dim2=[dim2], # Kernelhöhe des Filters
                                        dim3=[dim3], # Kernelbreite des Filters
                                        )

            # Fehlerhaftes Modell ausführen
            faulty_accuracy, invalid = evaluate_fast(faulty_model, images, labels)
            injection_count += 1
            if injection_count % 500 == 0: print(f"Fertig: {injection_count} Injektionen")
            # als Liste speichern, damit alles dann als csv geschrieben werden kann
            rows.append(dict(
                layer=layer_idx, 
                k=idx[0], 
                dim1=idx[1],
                dim2=idx[2] if len(idx) > 2 else None,
                dim3=idx[3] if len(idx) > 3 else None,
                bit=30, 
                accuracy=faulty_accuracy,
                invalid=invalid
            ))
    # alle Daten in csv schreiben
    df = pd.DataFrame(rows)
    df.to_csv(f"{selected_model}_weight_sweep_injection_results.csv", index=False)

if __name__ == "__main__":
    main()
