#!/usr/bin/env python
"""Genera las figuras de la presentación a partir de los datos y resultados reales.

Toda figura que no corresponda a un resultado experimental se rotula como esquema,
según la Prioridad 5 del planeamiento.
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from huaicos.climate.openmeteo import CLIMATE_COLUMNS
from huaicos.dataset.protocols import LIO_TEST, LIO_VAL

RAIZ = Path(__file__).resolve().parents[1]
DERIVED = RAIZ / "data" / "derived"
CACHE = DERIVED / "cache"
RESULTADOS = RAIZ / "data" / "results"
FIGURAS = RAIZ / "docs" / "figuras"

plt.rcParams.update(
    {"figure.dpi": 130, "savefig.bbox": "tight", "font.size": 9, "axes.grid": False}
)


def _guardar(fig, nombre: str) -> None:
    ruta = FIGURAS / nombre
    fig.savefig(ruta)
    plt.close(fig)
    print(f"  {ruta.relative_to(RAIZ)}")


def fig_mapa(inv: pd.DataFrame, lio_test: tuple, lio_val: tuple) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.2))
    anot = inv[inv["annotated"]]
    ax.scatter(
        inv.loc[~inv["annotated"], "lon"],
        inv.loc[~inv["annotated"], "lat"],
        s=4, c="#c9ced6", label=f"sin anotar (n={len(inv) - len(anot)})", zorder=1,
    )
    for etiqueta, invs, color in (
        ("train", None, "#2c6fbb"),
        ("val (regiones no vistas)", lio_val, "#e8a33d"),
        ("test (regiones no vistas)", lio_test, "#c8352b"),
    ):
        if invs is None:
            sub = anot[~anot["inventory"].isin(set(lio_test) | set(lio_val))]
        else:
            sub = anot[anot["inventory"].isin(invs)]
        ax.scatter(sub["lon"], sub["lat"], s=8, c=color, label=f"{etiqueta} (n={len(sub)})", zorder=2)

    # Etiquetar cada región: sin nombres, 16 puntos en un mapamundi no dicen nada.
    centros = anot.groupby("inventory")[["lon", "lat"]].mean()
    for nombre, (lon, lat) in centros.iterrows():
        destino = (
            "test" if nombre in lio_test else "val" if nombre in lio_val else "train"
        )
        color = {"test": "#c8352b", "val": "#b07a20", "train": "#2c6fbb"}[destino]
        ax.annotate(
            nombre,
            (lon, lat),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=5.8,
            color=color,
            weight="bold" if destino != "train" else "normal",
        )

    ax.scatter([-76.70], [-11.93], marker="*", s=260, c="#111", zorder=4, label="Chosica (destino)")
    ax.annotate(
        "Chosica", (-76.70, -11.93), textcoords="offset points", xytext=(8, -12),
        fontsize=7, weight="bold",
    )
    ax.set(xlabel="longitud", ylabel="latitud", xlim=(-180, 180), ylim=(-60, 75))
    ax.set_title(
        "Fig. 1 — Cobertura de Sen12Landslides y protocolo leave-inventory-out\n"
        "Las regiones de test nunca se ven en entrenamiento: es el proxy de la transferencia a Chosica",
        fontsize=9,
    )
    ax.legend(
        fontsize=6.5, loc="lower left", ncol=2, framealpha=0.9,
        title="conteos del inventario completo (13,628 patches)", title_fontsize=6,
    )
    ax.grid(alpha=0.25, linewidth=0.4)
    _guardar(fig, "fig1_cobertura_global.png")


def fig_patch_ejemplo(index: pd.DataFrame) -> None:
    """RGB pre-evento + DEM + pendiente + NDVI + máscara de un patch real."""
    from huaicos.features.tensor import SPATIAL_CHANNELS

    spatial = np.load(CACHE / "spatial.npy", mmap_mode="r")
    masks = np.load(CACHE / "masks.npy", mmap_mode="r")

    candidatos = index[(index["cloud_frac"] == 0) & (index["positive_pixels"] > 400)]
    fila = candidatos.iloc[len(candidatos) // 2]
    r = int(fila["cache_row"])
    t = np.asarray(spatial[r], dtype=np.float32)

    def canal(nombre):
        return t[SPATIAL_CHANNELS.index(nombre)]

    rgb = np.stack([canal("B04"), canal("B03"), canal("B02")], axis=-1)
    rgb = np.clip(rgb / 3000.0, 0, 1)

    fig, axes = plt.subplots(1, 5, figsize=(13, 3.0))
    paneles = [
        (rgb, f"RGB pre-evento (frame {int(fila['frame_used'])})", None),
        (canal("DEM"), "DEM (m)", "terrain"),
        (canal("slope"), "pendiente (°)", "magma"),
        (canal("NDVI"), "NDVI", "RdYlGn"),
        (masks[r], "MASK (verdad de campo)", "gray"),
    ]
    for ax, (datos, titulo, cmap) in zip(axes, paneles):
        im = ax.imshow(datos, cmap=cmap)
        ax.set_title(titulo, fontsize=8)
        ax.set_xticks([]), ax.set_yticks([])
        if cmap is not None:
            fig.colorbar(im, ax=ax, fraction=0.046, shrink=0.85)

    fig.suptitle(
        f"Fig. 2 — Patch real {fila['patch_id']} | evento {fila['event_date']} | "
        f"Rain7d={fila['rain7d']:.0f} mm, Rain24={fila['rain24']:.0f} mm | "
        f"{int(fila['positive_pixels'])} px positivos ({100 * fila['positive_pixels'] / 16384:.1f}%)",
        fontsize=9,
    )
    _guardar(fig, "fig2_patch_ejemplo.png")


def fig_clima(index: pd.DataFrame) -> None:
    """Distribución de las variables climáticas antecedentes realmente extraídas."""
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.2))
    unidades = {
        "rain24": "mm", "rain72": "mm", "rain7d": "mm",
        "rain_max_1h": "mm/h", "soil_moisture_0_7": "m³/m³", "soil_moisture_7_28": "m³/m³",
    }
    for ax, col in zip(axes.ravel(), CLIMATE_COLUMNS):
        datos = index[col].dropna()
        ax.hist(datos, bins=45, color="#2c6fbb", edgecolor="white", linewidth=0.3)
        ax.axvline(datos.median(), color="#c8352b", linestyle="--", linewidth=1.2)
        ax.set_title(f"{col}  (mediana {datos.median():.2f} {unidades[col]})", fontsize=8)
        ax.set_xlabel(unidades[col], fontsize=7)
        ax.tick_params(labelsize=7)
    fig.suptitle(
        "Fig. 3 — Condiciones antecedentes extraídas de ERA5 / ERA5-Land para "
        f"{len(index)} patches\nVentanas semiabiertas [D-Δ, D): ninguna hora del día del evento entra",
        fontsize=9,
    )
    fig.tight_layout()
    _guardar(fig, "fig3_clima.png")


def _valor(resumen: pd.DataFrame, protocolo: str, modelo: str, metrica: str) -> float:
    """Valor de la métrica, o NaN si esa corrida todavía no terminó."""
    fila = resumen[(resumen.protocolo == protocolo) & (resumen.modelo == modelo)]
    return float(fila[metrica].iloc[0]) if len(fila) else float("nan")


def fig_ablacion(resumen: pd.DataFrame) -> None:
    """A vs B en los dos protocolos, con el benchmark publicado como referencia."""
    benchmark = {"ConvGRU": 0.59, "U-TAE": 0.55, "Unet3D": 0.59, "U-ConvLSTM": 0.63}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    for ax, metrica in zip(axes, ("test_f1", "test_iou")):
        protocolos = list(dict.fromkeys(resumen["protocolo"]))
        x = np.arange(len(protocolos))
        ancho = 0.36
        for i, (modelo, color) in enumerate(
            (("A_sin_clima", "#7f8c9b"), ("B_con_clima", "#2c6fbb"))
        ):
            valores = [_valor(resumen, p, modelo, metrica) for p in protocolos]
            barras = ax.bar(x + (i - 0.5) * ancho, valores, ancho, label=modelo, color=color)
            ax.bar_label(barras, fmt="%.3f", fontsize=7, padding=1)

        if metrica == "test_f1":
            for nombre, valor in benchmark.items():
                ax.axhline(valor, color="#c8352b", linestyle=":", linewidth=0.8, alpha=0.6)
            ax.text(
                len(protocolos) - 0.5, max(benchmark.values()),
                "benchmark espacio-temporal\n(100 épocas, 3 semillas)",
                fontsize=6, color="#c8352b", va="bottom", ha="right",
            )
        ax.set_xticks(x, ["split oficial\n(comparte región)", "leave-region-out\n(región no vista)"][: len(protocolos)], fontsize=8)
        ax.set_ylabel(metrica.replace("test_", "").upper())
        ax.legend(fontsize=7)
        ax.grid(axis="y", alpha=0.25, linewidth=0.4)

    fig.suptitle(
        "Fig. 4 — Ablación: ¿aporta el clima antecedente?\n"
        "La conclusión sale del protocolo leave-region-out; el oficial se muestra por comparabilidad",
        fontsize=9,
    )
    fig.tight_layout()
    _guardar(fig, "fig4_ablacion.png")


def fig_predicciones(index: pd.DataFrame) -> None:
    """Verdad de campo vs. predicción real del mejor modelo en regiones no vistas."""
    import torch

    from huaicos.dataset.cache_dataset import HuaicoDataset, NormStats
    from huaicos.features.tensor import CLIMATE_CHANNELS, SPATIAL_CHANNELS
    from huaicos.models.unet import UNet2D

    pesos = RESULTADOS / "best_lio_B_con_clima.pt"
    if not pesos.exists():
        print("  (sin pesos guardados: se omite la Fig. 5)")
        return

    spatial = np.load(CACHE / "spatial.npy", mmap_mode="r")
    masks = np.load(CACHE / "masks.npy", mmap_mode="r")
    climate = index[list(CLIMATE_CHANNELS)].to_numpy(dtype=np.float32)
    norm = NormStats.load(RESULTADOS / "norm_lio.json")
    resultado = json.loads((RESULTADOS / "run_lio_B_con_clima.json").read_text())
    umbral = resultado["threshold"]

    modelo = UNet2D(in_channels=len(SPATIAL_CHANNELS) + len(CLIMATE_CHANNELS), base=32)
    modelo.load_state_dict(torch.load(pesos, map_location="cpu"))
    modelo.eval()

    # Un patch por región de test: la figura ilustra generalización, así que cuatro
    # ejemplos de la misma región no muestran nada.
    elegibles = index[
        index["inventory"].isin(LIO_TEST)
        & (index["positive_pixels"] > 250)
        & (index["cloud_frac"] <= 0.1)
    ]
    candidatos = (
        elegibles.sort_values(["inventory", "positive_pixels"], ascending=[True, False])
        .groupby("inventory")
        .head(1)
    )
    ds = HuaicoDataset(
        spatial, masks, climate,
        rows=candidatos.index.to_numpy(), norm=norm, use_climate=True,
    )

    fig, axes = plt.subplots(3, len(ds), figsize=(3.0 * len(ds), 8.2))
    for col in range(len(ds)):
        x, y = ds[col]
        with torch.no_grad():
            prob = torch.sigmoid(modelo(x.unsqueeze(0)))[0, 0].numpy()
        fila_meta = candidatos.iloc[col]
        r = int(fila_meta["cache_row"])
        rgb = np.clip(
            np.stack(
                [np.asarray(spatial[r][SPATIAL_CHANNELS.index(b)], dtype=np.float32)
                 for b in ("B04", "B03", "B02")], axis=-1,
            ) / 3000.0, 0, 1,
        )
        axes[0, col].imshow(rgb)
        axes[0, col].set_title(f"{fila_meta['inventory']}\nRGB pre-evento", fontsize=7)
        axes[1, col].imshow(masks[r], cmap="gray")
        axes[1, col].set_title("verdad de campo", fontsize=7)
        im = axes[2, col].imshow(prob, cmap="inferno", vmin=0, vmax=1)
        axes[2, col].set_title(f"P(deslizamiento), umbral={umbral:.2f}", fontsize=7)
        fig.colorbar(im, ax=axes[2, col], fraction=0.046, shrink=0.8)
        for f in range(3):
            axes[f, col].set_xticks([]), axes[f, col].set_yticks([])

    fig.suptitle(
        "Fig. 5 — Predicciones reales del Modelo B en regiones NO vistas en entrenamiento",
        fontsize=9,
    )
    fig.tight_layout()
    _guardar(fig, "fig5_predicciones.png")


def main() -> None:
    FIGURAS.mkdir(parents=True, exist_ok=True)
    print("generando figuras:")

    inv = pd.read_csv(DERIVED / "inventory.csv")
    index = pd.read_csv(CACHE / "index.csv")

    fig_mapa(inv, LIO_TEST, LIO_VAL)
    fig_patch_ejemplo(index)
    fig_clima(index)

    resumen_path = RESULTADOS / "ablation_summary.csv"
    if resumen_path.exists():
        fig_ablacion(pd.read_csv(resumen_path))
    else:
        print("  (sin ablation_summary.csv: se omiten las Figs. 4 y 5)")
        return
    fig_predicciones(index)


if __name__ == "__main__":
    main()
