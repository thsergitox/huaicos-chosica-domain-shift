#!/usr/bin/env python
"""Precomputa los tensores espaciales a un memmap para que el entrenamiento sea GPU-bound.

Cohorte: patches anotados, de **un solo evento**, con índice pre-evento resuelto y con
las seis features climáticas disponibles. La fracción de nubes del frame elegido se
registra pero NO se filtra acá: el umbral se decide al entrenar, y así queda contado
cuántos patches se pierden por nubes.

Salidas:
  data/derived/cache/spatial.npy   float16 (N, 14, 128, 128)  — bandas SIN normalizar
  data/derived/cache/masks.npy     uint8   (N, 128, 128)
  data/derived/cache/index.csv     una fila por patch, con clima y cloud_frac
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from huaicos.climate.openmeteo import CLIMATE_COLUMNS
from huaicos.features.frames import select_pre_event_frame
from huaicos.features.tensor import SPATIAL_CHANNELS, build_spatial_tensor

RAIZ = Path(__file__).resolve().parents[1]
DERIVED = RAIZ / "data" / "derived"
CACHE = DERIVED / "cache"


def _procesar(args: tuple[int, str, int]) -> tuple[int, np.ndarray, np.ndarray, int, float]:
    fila, path, pre_index = args
    with xr.open_dataset(path) as ds:
        scl = ds["SCL"].transpose("time", "y", "x").values
    frame, cloud_frac = select_pre_event_frame(scl, pre_index=int(pre_index))
    tensor, mask = build_spatial_tensor(path, frame_index=frame)
    return fila, tensor.astype(np.float16), mask, frame, cloud_frac


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)

    inv = pd.read_csv(DERIVED / "inventory.csv")
    clima = pd.read_csv(DERIVED / "climate_features.csv")

    cohorte = (
        inv[inv["annotated"] & (inv["n_events"] == 1) & inv["pre_index"].notna()]
        .merge(clima, on="patch_id", how="inner")
        .dropna(subset=list(CLIMATE_COLUMNS))
        .sort_values("patch_id")
        .reset_index(drop=True)
    )
    n = len(cohorte)
    print(f"cohorte: {n} patches")
    print(f"  inventarios: {cohorte['inventory'].nunique()}")
    print(f"  en split oficial: {int(cohorte['official_split'].notna().sum())}")

    spatial = np.lib.format.open_memmap(
        CACHE / "spatial.npy", mode="w+", dtype=np.float16, shape=(n, len(SPATIAL_CHANNELS), 128, 128)
    )
    masks = np.lib.format.open_memmap(
        CACHE / "masks.npy", mode="w+", dtype=np.uint8, shape=(n, 128, 128)
    )

    tareas = [
        (i, fila.path, fila.pre_index) for i, fila in enumerate(cohorte.itertuples(index=False))
    ]
    frames, fracciones = np.zeros(n, dtype=np.int16), np.zeros(n, dtype=np.float32)

    with ProcessPoolExecutor(max_workers=8) as pool:
        for fila, tensor, mask, frame, frac in tqdm(
            pool.map(_procesar, tareas, chunksize=16), total=n
        ):
            spatial[fila] = tensor
            masks[fila] = mask
            frames[fila] = frame
            fracciones[fila] = frac

    spatial.flush()
    masks.flush()

    cohorte["cache_row"] = np.arange(n)
    cohorte["frame_used"] = frames
    cohorte["cloud_frac"] = fracciones
    columnas = [
        "patch_id", "cache_row", "inventory", "official_split", "lio_split",
        "event_date", "date_confidence_min", "pre_index", "frame_used", "cloud_frac",
        "positive_pixels", "lat", "lon", *CLIMATE_COLUMNS,
    ]
    cohorte[columnas].to_csv(CACHE / "index.csv", index=False)

    print(f"\nescrito {CACHE}")
    print(f"  spatial.npy: {spatial.nbytes / 1e9:.2f} GB")
    print("\nnubosidad del frame elegido:")
    print(pd.Series(fracciones).describe().to_string())
    for umbral in (0.1, 0.2, 0.3, 0.5):
        print(f"  cloud_frac <= {umbral}: {int((fracciones <= umbral).sum())} patches")
    print("\nfracción positiva de la máscara:")
    frac_pos = masks.reshape(n, -1).mean(axis=1)
    print(pd.Series(frac_pos).describe().to_string())


if __name__ == "__main__":
    main()
