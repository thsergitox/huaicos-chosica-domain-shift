#!/usr/bin/env python
"""Caché de control: el MISMO pipeline pero con el frame POST-evento.

Es un experimento de una sola variable. Todo lo demás —cohorte, orden de filas, canales,
máscara, clima, splits, arquitectura, loss, semilla— queda idéntico a `data/derived/cache`.
Lo único que cambia es cuál de los 15 frames entra a la red:

  cache        frame pre-evento  -> la cicatriz NO está en la entrada -> PREDICCIÓN
  cache_post   frame post-evento -> la cicatriz SÍ está en la entrada -> DETECCIÓN

La detección es la tarea del benchmark publicado (`S12LS-LD` = *supervised landslide
detection*), cuyo loader oficial pasa los 15 pasos temporales sin filtrar por
`pre_post_dates`. Comparar las dos corridas separa cuánto del rendimiento viene de la
TAREA y cuánto de nuestra implementación.

Uso:
  python scripts/14_postevent_cache.py
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from huaicos.features.frames import select_post_event_frame
from huaicos.features.tensor import SPATIAL_CHANNELS, build_spatial_tensor

RAIZ = Path(__file__).resolve().parents[1]
DERIVED = RAIZ / "data" / "derived"
CACHE = DERIVED / "cache"
CACHE_POST = DERIVED / "cache_post"


def _procesar(args: tuple[int, str, int]) -> tuple[int, np.ndarray, np.ndarray, int, float]:
    fila, path, post_index = args
    with xr.open_dataset(path) as ds:
        scl = ds["SCL"].transpose("time", "y", "x").values
    frame, cloud_frac = select_post_event_frame(scl, post_index=int(post_index))
    tensor, mask = build_spatial_tensor(path, frame_index=frame)
    return fila, tensor.astype(np.float16), mask, frame, cloud_frac


def main() -> None:
    CACHE_POST.mkdir(parents=True, exist_ok=True)

    index = pd.read_csv(CACHE / "index.csv")
    rutas = pd.read_csv(DERIVED / "inventory.csv").set_index("patch_id")

    # `pre_post_dates` son índices consecutivos (verificado en §3.3 del registro de
    # decisiones): el primer frame post-evento es `pre_index + 1`.
    index["post_index"] = index["pre_index"].astype(int) + 1
    index["n_times"] = rutas.loc[index["patch_id"], "n_times"].to_numpy()
    sin_post = index["post_index"] >= index["n_times"]
    if sin_post.any():
        print(f"ojo: {int(sin_post.sum())} patches sin frame post-evento; se les asigna el último")
        index.loc[sin_post, "post_index"] = index.loc[sin_post, "n_times"] - 1

    n = len(index)
    print(f"cohorte: {n} patches (idéntica a {CACHE.name}, mismo orden)")

    spatial = np.lib.format.open_memmap(
        CACHE_POST / "spatial.npy", mode="w+", dtype=np.float16,
        shape=(n, len(SPATIAL_CHANNELS), 128, 128),
    )
    masks = np.lib.format.open_memmap(
        CACHE_POST / "masks.npy", mode="w+", dtype=np.uint8, shape=(n, 128, 128)
    )

    tareas = [
        (i, rutas.loc[p, "path"], int(pi))
        for i, (p, pi) in enumerate(zip(index["patch_id"], index["post_index"]))
    ]
    frames, nubes = np.zeros(n, dtype=int), np.zeros(n, dtype=np.float32)
    with ProcessPoolExecutor(max_workers=6) as pool:
        for fila, tensor, mask, frame, frac in tqdm(
            pool.map(_procesar, tareas, chunksize=16), total=n
        ):
            spatial[fila], masks[fila] = tensor, mask
            frames[fila], nubes[fila] = frame, frac

    spatial.flush()
    masks.flush()

    salida = index.drop(columns=["post_index", "n_times"]).copy()
    salida["frame_used"] = frames
    salida["cloud_frac"] = nubes
    salida.to_csv(CACHE_POST / "index.csv", index=False)

    original = pd.read_csv(CACHE / "index.csv")
    print(f"\nframe usado: pre mediana {original['frame_used'].median():.0f} -> "
          f"post mediana {np.median(frames):.0f}")
    print(f"nubosidad: pre media {original['cloud_frac'].mean():.4f} -> "
          f"post media {nubes.mean():.4f}")
    print(f"máscaras idénticas a la caché pre: "
          f"{bool((np.asarray(masks).sum(axis=(1, 2)) == original['positive_pixels'].to_numpy()).all())}")
    print(f"escrito en {CACHE_POST}")


if __name__ == "__main__":
    main()
