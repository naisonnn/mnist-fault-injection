# Diese Datei nimmt eine .csv-Datei entgegen.
# Die .csv-Datei sollte folgende Einträge haben: 
# layer, k, dim1, dim2, dim3, bit, accuracy
# dann wird daraus pro Layer ein Diagramm erstellt, sind dim2/dim3 nicht gegeben,
# es wird davon ausgegangen, dass es sich um einen nn.Linear-Layer handelt und eine Heatmap
# wird erstellt, welche x-Achse Eingangsneuron, y-Achse Ausgangsneuron und als Farbe, die
# die Accuracy anzeigt

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("csv_file", help="Pfad zur results.csv")
parser.add_argument(
    "model_type", choices=("cnn", "mlp"), nargs="?", default="cnn",
    help="Modelltyp (Standard: cnn)",
)
args = parser.parse_args()

show_feature_maps = args.model_type == "cnn"

df = pd.read_csv(args.csv_file)


def is_linear_layer(layer_df):
    # Linear, wenn dim2 und dim3 in allen Zeilen leer sind
    return layer_df["dim2"].isna().all() and layer_df["dim3"].isna().all()

for layer_idx, layer_df in df.groupby("layer"):
    if is_linear_layer(layer_df):
        ncols = 2 if show_feature_maps else 1
        fig, axes = plt.subplots(1, ncols, figsize=(7 * ncols, 5), squeeze=False)

        # 1. Heatmap: Ausgangsneuron x Eingangsneuron
        ax = axes[0, 0]
        pivot = layer_df.pivot_table(
            index="k", columns="dim1", values="accuracy", aggfunc="min"
        )
        im = ax.imshow(pivot, aspect="auto", origin="lower")
        fig.colorbar(im, ax=ax, label="Accuracy")
        ax.set_xlabel("Eingangsneuron (dim1)")
        ax.set_ylabel("Ausgangsneuron (k)")
        ax.set_title("Pro Gewichtsposition")

        if show_feature_maps:
            # 2. Mittlere Accuracy pro Merkmalskarte und Ausgangsneuron
            ax = axes[0, 1]
            layer_df = layer_df.assign(channel=layer_df["dim1"] // 49)
            pivot_ch = layer_df.pivot_table(
                index="k", columns="channel", values="accuracy", aggfunc="mean"
            ).reindex(index=range(10), columns=range(16))
            im = ax.imshow(pivot_ch, aspect="auto", origin="lower")
            fig.colorbar(im, ax=ax, label="Accuracy")
            ax.set_xticks(range(16))
            ax.set_yticks(range(10))
            ax.set_xlabel("Merkmalskarte")
            ax.set_ylabel("Ausgangsneuron (k)")
            ax.set_title("Pro Merkmalskarte")

        fig.suptitle(f"Layer {layer_idx} (Linear)")
        fig.tight_layout()
        fig.savefig(f"layer_{layer_idx}_heatmaps.png", dpi=150)
        plt.close(fig)

    else:
        filters = layer_df["k"].to_numpy(dtype=int)
        channels = layer_df["dim1"].to_numpy(dtype=int)
        kernel_rows = layer_df["dim2"].to_numpy(dtype=int)
        kernel_cols = layer_df["dim3"].to_numpy(dtype=int)
        kernel_height = kernel_rows.max() + 1
        kernel_width = kernel_cols.max() + 1
        n_filters = filters.max() + 1
        n_channels = channels.max() + 1

        # Ein Kernelblock pro Filter und Eingangskanal, Minimum über alle Bits.
        heatmap = np.full((n_filters * kernel_height, n_channels * kernel_width), np.nan)
        rows = filters * kernel_height + kernel_rows
        cols = channels * kernel_width + kernel_cols
        np.fmin.at(heatmap, (rows, cols), layer_df["accuracy"].to_numpy())

        fig, ax = plt.subplots(figsize=(8, 8))
        im = ax.imshow(heatmap, origin="upper", interpolation="nearest")
        fig.colorbar(im, ax=ax, label="Accuracy")
        ax.set_xticks(np.arange(n_channels) * kernel_width + (kernel_width - 1) / 2,
                      labels=range(n_channels))
        ax.set_yticks(np.arange(n_filters) * kernel_height + (kernel_height - 1) / 2,
                      labels=range(n_filters))
        ax.set_xticks(np.arange(1, n_channels) * kernel_width - 0.5, minor=True)
        ax.set_yticks(np.arange(1, n_filters) * kernel_height - 0.5, minor=True)
        ax.grid(which="minor", color="white", linewidth=0.5)
        ax.tick_params(which="minor", length=0)
        ax.set_xlabel("Eingangskanal (dim1)")
        ax.set_ylabel("Ausgabefilter (k)")
        ax.set_title(f"Layer {layer_idx} (Conv2d)")
        fig.tight_layout()
        fig.savefig(f"layer_{layer_idx}_heatmaps.png", dpi=150)
        plt.close(fig)
