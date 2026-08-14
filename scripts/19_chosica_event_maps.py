#!/usr/bin/env python3
"""Produce event-date maps for Chosica and the train pre/post explanation plot.

The model only accepts Sentinel-2 inputs.  Dates before the first Sentinel-2
observations are therefore reported explicitly as unavailable instead of being
given a fabricated map.  For available dates the script rebuilds the Chosica
input with the same 14 spatial channels + six Open-Meteo features and runs the
leave-inventory-out Model B used by the main analysis.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.geometry import box
from shapely.ops import transform as shapely_transform

ROOT = Path(__file__).resolve().parents[1]
CHOSICA_EVENTS = ROOT / "data" / "derived" / "chosica_events"
RESULTS = ROOT / "data" / "results"
FIGURES = ROOT / "docs" / "figuras"
POINTS_DIR = ROOT / "notebooks" / "zipfolder"
AOI_SHAPE = ROOT / "notebooks" / "Chosica" / "lurigancho_chosica.shp"

EVENT_DATES = (
    "1987-03-09",
    "2012-04-05",
    "2015-03-23",
    "2017-01-15",
    "2023-03-14",
    "2023-03-15",
)
SENTINEL2_START = date(2015, 6, 23)


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


infer = load_module(ROOT / "scripts" / "12_chosica_inference.py", "chosica_inference")
from huaicos.dataset.cache_dataset import NormStats  # noqa: E402
from huaicos.features.tensor import CLIMATE_CHANNELS, SPATIAL_CHANNELS  # noqa: E402


def event_dir(event_date: str) -> Path:
    return CHOSICA_EVENTS / event_date


def ensure_event_input(event_date: str) -> tuple[Path, str]:
    """Build an event-specific input and return its directory and status."""
    if date.fromisoformat(event_date) < SENTINEL2_START:
        return event_dir(event_date), "sin Sentinel-2 pre-evento: no se puede inferir"

    out = event_dir(event_date)
    if not (out / "patches_spatial.npy").exists():
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "09_chosica_patches.py"),
                "--event-date",
                event_date,
                "--patches-por-lado",
                "10",
                "--output-dir",
                str(out),
            ],
            check=True,
        )
    return out, "disponible"


def transformed_boundary(aoi: dict):
    """Load the user's Chosica polygon and express it in image pixel coordinates."""
    if not AOI_SHAPE.exists():
        return None
    gdf = gpd.read_file(AOI_SHAPE).to_crs(aoi["crs"])
    west, south, east, north = aoi["bounds"]
    scale = aoi["pixel_size_m"]
    clip = box(west, south, east, north)

    def pixel_coords(x, y, z=None):
        return ((x - west) / scale, (north - y) / scale)

    # The supplied shapefile is the complete Lurigancho-Chosica district, larger
    # than the 12.8 km model AOI.  Clip it before plotting so it cannot expand the
    # image axes and make the raster appear as a small corner.
    return [
        shapely_transform(pixel_coords, geometry.intersection(clip))
        for geometry in gdf.geometry
        if not geometry.intersection(clip).is_empty
    ]


def reported_points(aoi: dict) -> gpd.GeoDataFrame:
    """Load optional GEOCATMIN points; keep the map usable without ignored raw data."""
    try:
        return infer.puntos_geocatmin(aoi)
    except (FileNotFoundError, OSError):
        return gpd.GeoDataFrame({"col": [], "fila": []}, geometry=[])


def rgb_image(lienzo: np.ndarray) -> np.ndarray:
    idx = {name: i for i, name in enumerate(SPATIAL_CHANNELS)}
    rgb = np.stack([lienzo[idx[name]] for name in ("B04", "B03", "B02")], axis=-1)
    lo, hi = np.nanpercentile(rgb, [2, 98])
    return np.clip((rgb - lo) / max(hi - lo, 1e-6), 0, 1)


def plot_boundary(ax, boundaries, **kwargs) -> None:
    if not boundaries:
        return
    for geometry in boundaries:
        if geometry.geom_type == "Polygon":
            x, y = geometry.exterior.xy
            ax.plot(x, y, **kwargs)
        else:
            for line in geometry.geoms:
                x, y = line.xy
                ax.plot(x, y, **kwargs)


def run_event(event_date: str, out: Path) -> dict:
    """Infer Model B and create one three-panel map for an available date."""
    aoi = json.loads((out / "aoi_meta.json").read_text())
    patches = np.load(out / "patches_spatial.npy")
    spatial = np.load(out / "aoi_spatial.npy")
    meta = pd.read_csv(out / "patches_index.csv")
    climate = meta[list(CLIMATE_CHANNELS)].to_numpy(dtype=np.float32)
    norm = NormStats.load(RESULTS / "norm_lio.json")
    x = infer.entrada(patches, climate, norm, usa_clima=True)
    device = infer.torch.device("cuda" if infer.torch.cuda.is_available() else "cpu")
    weights = RESULTS / "best_lio_B_con_clima.pt"
    probabilities = infer.ensamblar(
        infer.predecir(weights, x, device=device), meta, int(aoi["lado_px"])
    )
    summary = pd.read_csv(RESULTS / "ablation_summary.csv")
    match = summary[(summary["protocolo"] == "lio") & (summary["modelo"] == "B_con_clima")]
    if len(match):
        threshold = float(match.iloc[0]["umbral"])
    else:
        # `ablation_summary.csv` can be a reduced export (for example only lio_rain);
        # the canonical lio run keeps its selected validation threshold in its JSON.
        run = json.loads((RESULTS / "run_lio_B_con_clima.json").read_text())
        threshold = float(run["threshold"])
    points = reported_points(aoi)
    boundaries = transformed_boundary(aoi)
    selected_date = aoi["item_datetime"][:10]
    cloud = float(aoi["unusable_fraction_aoi"])

    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18, 7.2), constrained_layout=True)
    axes[0].imshow(rgb_image(spatial))
    axes[0].set_title(f"Sentinel-2 RGB pre-evento\nframe {selected_date}")
    plot_boundary(axes[0], boundaries, color="cyan", lw=1.0)

    idx_slope = SPATIAL_CHANNELS.index("slope")
    axes[1].imshow(spatial[idx_slope], cmap="magma", vmin=0, vmax=60)
    axes[1].set_title("Pendiente\nCopernicus GLO-30")
    plot_boundary(axes[1], boundaries, color="cyan", lw=1.0)

    image = axes[2].imshow(probabilities, cmap="inferno", vmin=0, vmax=1)
    if len(points):
        axes[2].scatter(points["col"], points["fila"], s=7, c="cyan", linewidths=0, alpha=0.8)
    plot_boundary(axes[2], boundaries, color="cyan", lw=1.0)
    axes[2].set_title(
        f"Probabilidad lio/B con clima\nevento {event_date}, umbral {threshold:.2f}"
    )
    fig.colorbar(image, ax=axes[2], fraction=0.046, label="probabilidad")
    for axis in axes:
        axis.set_xticks([])
        axis.set_yticks([])
    fig.suptitle(
        f"Chosica — referencia {event_date} | frame pre-evento {selected_date} | "
        f"nubosidad/SCL AOI {cloud:.1%}\n"
        "cian: puntos reportados/limite del shapefile; salida exploratoria, no ground truth",
        fontsize=12,
    )
    path = FIGURES / f"chosica_mapa_{event_date}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)

    np.savez_compressed(out / "mapa_probabilidad_lio_B_con_clima.npz", mapa=probabilities)
    summary = {
        "event_date": event_date,
        "status": "disponible",
        "frame_pre_event": selected_date,
        "cloud_frac_aoi": cloud,
        "prob_media": float(np.nanmean(probabilities)),
        "prob_p99": float(np.nanpercentile(probabilities, 99)),
        "frac_area_marcada": float(np.nanmean(probabilities > threshold)),
        "map_path": str(path.relative_to(ROOT)),
    }
    pd.DataFrame([summary]).to_csv(RESULTS / f"chosica_inferencia_{event_date}.csv", index=False)
    return summary


def availability_plot(rows: list[dict]) -> None:
    """Make a slide-friendly audit of the requested historical dates."""
    fig, ax = plt.subplots(figsize=(15, 5.5))
    ax.axis("off")
    for i, row in enumerate(rows):
        x = (i + 0.5) / len(rows)
        available = row["status"] == "disponible"
        color = "#d5f5e3" if available else "#fdebd0"
        ax.text(
            x,
            0.73,
            row["event_date"],
            transform=ax.transAxes,
            fontsize=13,
            fontweight="bold",
            ha="center",
        )
        ax.text(
            x,
            0.54,
            "SENTINEL-2\npre-evento disponible" if available else "SIN SENTINEL-2\nno se fabrica mapa",
            transform=ax.transAxes,
            fontsize=11,
            ha="center",
            va="center",
            bbox={"boxstyle": "round,pad=0.7", "facecolor": color, "edgecolor": "#555"},
        )
        detail = (
            row.get("frame_pre_event", "")
            if available
            else "Sentinel-2 comenzó en 2015-06-23"
        )
        ax.text(x, 0.22, detail, transform=ax.transAxes, fontsize=8, ha="center", wrap=True)
    ax.set_title(
        "Auditoría temporal de eventos solicitados — el modelo requiere una escena Sentinel-2 anterior",
        fontsize=14,
        pad=18,
    )
    fig.savefig(FIGURES / "chosica_eventos_disponibilidad.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def probability_comparison_plot(rows: list[dict]) -> None:
    """Compare the probability surfaces for all dates with valid inputs."""
    valid = [row for row in rows if row["status"] == "disponible"]
    if not valid:
        return
    fig, axes = plt.subplots(1, len(valid), figsize=(6 * len(valid), 5.4), squeeze=False)
    axes = axes[0]
    fig.subplots_adjust(top=0.76, wspace=0.06)
    for axis, row in zip(axes, valid):
        out = event_dir(row["event_date"])
        aoi = json.loads((out / "aoi_meta.json").read_text())
        mapa = np.load(out / "mapa_probabilidad_lio_B_con_clima.npz")["mapa"]
        axis.imshow(mapa, cmap="inferno", vmin=0, vmax=1)
        points = reported_points(aoi)
        if len(points):
            axis.scatter(points["col"], points["fila"], s=5, c="cyan", linewidths=0, alpha=0.75)
        plot_boundary(axis, transformed_boundary(aoi), color="cyan", lw=0.8)
        axis.set_title(
            f"evento {row['event_date']}\npre: {row['frame_pre_event']}\n"
            f"área > umbral: {row['frac_area_marcada']:.1%}"
        )
        axis.set_xticks([])
        axis.set_yticks([])
    fig.colorbar(axes[-1].images[0], ax=axes.tolist(), fraction=0.02, label="probabilidad")
    fig.suptitle(
        "Chosica — comparación temporal de salidas lio/B con clima\n"
        "cian: referencia geográfica; no son máscaras locales ni métricas de exactitud",
        fontsize=13,
        y=0.98,
    )
    fig.savefig(FIGURES / "chosica_eventos_probabilidades.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def pre_post_dataset_plot() -> None:
    """Show the actual pair used in the post-event control experiment."""
    pre = np.load(ROOT / "data" / "derived" / "cache" / "spatial.npy", mmap_mode="r")
    post = np.load(ROOT / "data" / "derived" / "cache_post" / "spatial.npy", mmap_mode="r")
    masks = np.load(ROOT / "data" / "derived" / "cache" / "masks.npy", mmap_mode="r")
    index = pd.read_csv(ROOT / "data" / "derived" / "cache" / "index.csv")
    candidates = index[(index["positive_pixels"] > 0) & (index["cloud_frac"] < 0.1)]
    row = candidates.sort_values("positive_pixels", ascending=False).iloc[0]
    i = int(row["cache_row"])
    post_index = pd.read_csv(ROOT / "data" / "derived" / "cache_post" / "index.csv")
    post_row = post_index[post_index["patch_id"] == row["patch_id"]].iloc[0]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), constrained_layout=True)
    axes[0].imshow(rgb_image(pre[i]))
    axes[0].set_title(f"Entrada usada\nframe pre-evento (índice {int(row['frame_used'])})")
    axes[1].imshow(rgb_image(post[i]))
    axes[1].set_title(f"Control evitado como entrada\nframe post-evento (índice {int(post_row['frame_used'])})")
    axes[2].imshow(masks[i], cmap="gray", vmin=0, vmax=1)
    axes[2].set_title("Etiqueta Y\nMASK histórica")
    for axis in axes:
        axis.set_xticks([])
        axis.set_yticks([])
    fig.suptitle(
        f"Sen12Landslides — patch {row['patch_id']} | evento {row['event_date']}\n"
        "Entrenamiento preventivo: X = antes; Y = máscara. El después sólo se usa para el control diagnóstico.",
        fontsize=13,
    )
    fig.savefig(FIGURES / "dataset_patch_pre_vs_post.png", dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dates", nargs="+", default=list(EVENT_DATES))
    args = parser.parse_args()

    rows = []
    for event_date in args.dates:
        out, status = ensure_event_input(event_date)
        if status != "disponible":
            rows.append({"event_date": event_date, "status": status})
            print(f"{event_date}: {status}")
            continue
        print(f"{event_date}: ejecutando inferencia")
        rows.append(run_event(event_date, out))

    pd.DataFrame(rows).to_csv(RESULTS / "chosica_eventos_solicitados.csv", index=False)
    availability_plot(rows)
    probability_comparison_plot(rows)
    pre_post_dataset_plot()
    print(f"Escrito {RESULTS / 'chosica_eventos_solicitados.csv'}")
    print(f"Figuras en {FIGURES}")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    main()
