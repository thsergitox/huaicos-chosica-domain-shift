#!/usr/bin/env python
"""Genera figuras de exposición: canales del train, Chosica y clima.

Las figuras son ilustrativas: muestran un patch representativo y no sustituyen las
tablas de métricas. Requiere que existan las cachés locales generadas por los scripts
03 y 09.

Salidas:
  docs/figuras/input_entrenamiento_14canales.png
  docs/figuras/input_chosica_14canales.png
  docs/figuras/clima_entrenamiento_vs_chosica.png
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from huaicos.features.tensor import CLIMATE_CHANNELS, SPATIAL_CHANNELS

FIGURAS = RAIZ / "docs" / "figuras"
TRAIN_SPATIAL = RAIZ / "data" / "derived" / "cache" / "spatial.npy"
TRAIN_MASKS = RAIZ / "data" / "derived" / "cache" / "masks.npy"
TRAIN_INDEX = RAIZ / "data" / "derived" / "cache" / "index.csv"
CHOSICA_SPATIAL = RAIZ / "data" / "derived" / "chosica" / "patches_spatial.npy"
CHOSICA_INDEX = RAIZ / "data" / "derived" / "chosica" / "patches_index.csv"


def _limits(channel: str, values: np.ndarray) -> tuple[float, float]:
    if channel in ("NDVI", "NDMI"):
        return -1.0, 1.0
    lo, hi = np.nanpercentile(values, [1, 99])
    if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
        lo, hi = float(np.nanmin(values)), float(np.nanmax(values))
    return float(lo), float(hi)


def _cmap(channel: str) -> str:
    if channel in ("NDVI", "NDMI"):
        return "RdYlGn"
    if channel == "DEM":
        return "terrain"
    if channel == "slope":
        return "magma"
    return "viridis"


def _plot_channels(data: np.ndarray, path: Path, title: str, subtitle: str, mask=None) -> None:
    n_panels = len(SPATIAL_CHANNELS) + (1 if mask is not None else 0)
    fig, axes = plt.subplots(4, 4, figsize=(16, 13), constrained_layout=True)
    axes = axes.ravel()
    for i, channel in enumerate(SPATIAL_CHANNELS):
        values = np.asarray(data[i], dtype=np.float32)
        lo, hi = _limits(channel, values)
        im = axes[i].imshow(values, cmap=_cmap(channel), vmin=lo, vmax=hi)
        axes[i].set_title(channel, fontsize=11, fontweight="bold")
        axes[i].set_xticks([])
        axes[i].set_yticks([])
        fig.colorbar(im, ax=axes[i], fraction=0.046, pad=0.02, shrink=0.78)
    if mask is not None:
        axes[14].imshow(mask, cmap="gray_r", vmin=0, vmax=1)
        axes[14].set_title("MASK (etiqueta)", fontsize=11, fontweight="bold")
        axes[14].set_xticks([])
        axes[14].set_yticks([])
    for i in range(n_panels, len(axes)):
        axes[i].axis("off")
    fig.suptitle(title, fontsize=18, fontweight="bold")
    fig.text(0.5, 0.01, subtitle, ha="center", fontsize=10, color="#555555")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _pick_training_row(index: pd.DataFrame) -> int:
    candidatos = index[(index["lio_split"] == "train") & (index["positive_pixels"] > 50)].copy()
    if candidatos.empty:
        candidatos = index[index["positive_pixels"] > 0].copy()
    objetivo = float(candidatos["positive_pixels"].median())
    return int((candidatos["positive_pixels"] - objetivo).abs().idxmin())


def main() -> None:
    FIGURAS.mkdir(parents=True, exist_ok=True)
    train_index = pd.read_csv(TRAIN_INDEX)
    train_spatial = np.load(TRAIN_SPATIAL, mmap_mode="r")
    train_masks = np.load(TRAIN_MASKS, mmap_mode="r")
    train_row = _pick_training_row(train_index)
    train_meta = train_index.loc[train_row]
    _plot_channels(
        np.asarray(train_spatial[train_row]),
        FIGURAS / "input_entrenamiento_14canales.png",
        "Input de entrenamiento: patch Sen12Landslides",
        f"patch={train_meta.patch_id} · región={train_meta.inventory} · frame pre-evento · 128×128 a 10 m",
        mask=np.asarray(train_masks[train_row]),
    )

    chosica_index = pd.read_csv(CHOSICA_INDEX)
    chosica_spatial = np.load(CHOSICA_SPATIAL, mmap_mode="r")
    chosica_row = len(chosica_index) // 2
    chosica_meta = chosica_index.iloc[chosica_row]
    _plot_channels(
        np.asarray(chosica_spatial[chosica_row]),
        FIGURAS / "input_chosica_14canales.png",
        "Input de inferencia: patch Chosica",
        f"patch {chosica_row} · Sentinel-2 {chosica_meta.get('cloud_frac', 0):.1%} nubes · 128×128 a 10 m · sin máscara local",
    )

    climate_train = train_index.loc[train_index["lio_split"] == "train", list(CLIMATE_CHANNELS)].median()
    climate_chosica = chosica_index.iloc[chosica_row][list(CLIMATE_CHANNELS)]
    x = np.arange(len(CLIMATE_CHANNELS))
    fig, ax = plt.subplots(figsize=(12, 5.5), constrained_layout=True)
    width = 0.38
    ax.bar(x - width / 2, climate_train.to_numpy(dtype=float), width, label="mediana train lio", color="#1f77b4")
    ax.bar(x + width / 2, climate_chosica.to_numpy(dtype=float), width, label="Chosica", color="#e67e22")
    ax.set_xticks(x, [c.replace("_", "\n") for c in CLIMATE_CHANNELS])
    ax.set_ylabel("valor de la variable (unidades originales)")
    ax.set_title("Contexto climático: train lio frente a Chosica")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(FIGURAS / "clima_entrenamiento_vs_chosica.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Figuras escritas en", FIGURAS)


if __name__ == "__main__":
    main()
