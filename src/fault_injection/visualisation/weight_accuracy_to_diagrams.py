# Diese Datei nimmt eine .csv Datei entgegen.
# Die csv Datei sollte folgende Einträge haben: 
# layer, k, dim1, dim2, dim3, bit, accuracy
# dann wird daraus pro layer ein Diagramm erstellt, sind dim2/dim3 nicht gegeben,
# wird davon ausgegangen es handelt sich um ein nn.Linear Layer und eine Heatmap wird erstellt,
# welche x-Achse Eingangsneuron, y-Achse Ausgangsneuron und als Farbe die Accuracy anzeigt

import argparse
import pandas as pd
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("csv_file", help="Pfad zur results.csv")
args = parser.parse_args()
# TODO: noch als Argument cnn oder mlp übergeben, da das zweite Diagramm nur wirklich sinn macht cnn, da mlps keine Merkmalskarten haben

df = pd.read_csv(args.csv_file)


def is_linear_layer(layer_df):
    # Linear, wenn dim2 und dim3 in allen Zeilen leer sind
    return layer_df["dim2"].isna().all() and layer_df["dim3"].isna().all()

for layer_idx, layer_df in df.groupby("layer"):
    if is_linear_layer(layer_df):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # 1. Heatmap: Ausgangsneuron x Eingangsneuron
        pivot = layer_df.pivot_table(
            index="k", columns="dim1", values="accuracy", aggfunc="min"
        )
        im = axes[0].imshow(pivot, aspect="auto", origin="lower")
        fig.colorbar(im, ax=axes[0], label="Accuracy")
        axes[0].set_xlabel("Eingangsneuron (dim1)")
        axes[0].set_ylabel("Ausgangsneuron (k)")
        axes[0].set_title("Pro Gewichtsposition")

        # 2. Aggregiert pro Merkmalskarte
        # In diesem Diagramm wird auf der x-Achse die Merkmalskarte und auf der y-Achse das Neuron der Linearschicht dargestellt.
        # pro Zelle werden also 49 Injektionen aggregiert, gerade wird der Durchschnitt genommen (aggfunc="mean")
        layer_df = layer_df.assign(channel=layer_df["dim1"] // 49)
        pivot_ch = layer_df.pivot_table(
            index="k", columns="channel", values="accuracy", aggfunc="mean"
        ).reindex(index=range(10), columns=range(16))
        im = axes[1].imshow(pivot_ch, aspect="auto", origin="lower")
        fig.colorbar(im, ax=axes[1], label="Accuracy")
        axes[1].set_xticks(range(16))
        axes[1].set_yticks(range(10))
        axes[1].set_xlabel("Merkmalskarte")
        axes[1].set_ylabel("Ausgangsneuron (k)")
        axes[1].set_title("Pro Merkmalskarte")

        fig.suptitle(f"Layer {layer_idx} (Linear)")
        fig.tight_layout()
        fig.savefig(f"layer_{layer_idx}_heatmaps.png", dpi=150)
        plt.close(fig)

    else:
        pass  # TODO: Diagramm für Conv2d