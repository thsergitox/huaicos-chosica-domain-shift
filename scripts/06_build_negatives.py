#!/usr/bin/env python
"""Incorpora los patches NO anotados como negativos con control emparejado.

Tres pasos:
  1. cada negativo hereda la fecha del positivo más cercano de su región
     (ver `huaicos.dataset.negatives` para el porqué de esta elección);
  2. se consulta el clima de las celdas nuevas, reutilizando la caché existente;
  3. se construye una caché extendida `cache_pn/` con positivos + negativos.

Salidas:
  data/derived/reference_dates.csv
  data/derived/climate_cache.csv          (ampliada en el mismo formato)
  data/derived/cache_pn/{spatial.npy,masks.npy,index.csv}
"""

import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from huaicos.climate.openmeteo import (
    CLIMATE_COLUMNS,
    OpenMeteoClient,
    build_query_plan,
)
from huaicos.dataset.negatives import assign_reference_dates
from huaicos.features.frames import select_pre_event_frame
from huaicos.features.tensor import SPATIAL_CHANNELS, build_spatial_tensor

RAIZ = Path(__file__).resolve().parents[1]
DERIVED = RAIZ / "data" / "derived"
CACHE_PN = DERIVED / "cache_pn"
CLIMATE_CACHE = DERIVED / "climate_cache.csv"


def _pre_index_desde_fecha(times_csv: str, fecha: str) -> int | None:
    """Último frame estrictamente anterior al día de referencia."""
    times = np.array(times_csv.split(","), dtype="datetime64[D]")
    previos = np.flatnonzero(times < np.datetime64(fecha, "D"))
    return int(previos[-1]) if previos.size else None


def _procesar(args) -> tuple:
    fila, path, pre_index = args
    with xr.open_dataset(path) as ds:
        scl = ds["SCL"].transpose("time", "y", "x").values
    frame, cloud_frac = select_pre_event_frame(scl, pre_index=int(pre_index))
    tensor, mask = build_spatial_tensor(path, frame_index=frame)
    return fila, tensor.astype(np.float16), mask, frame, cloud_frac


def main() -> None:
    CACHE_PN.mkdir(parents=True, exist_ok=True)
    inv = pd.read_csv(DERIVED / "inventory.csv")

    # ---- 1. fechas de referencia --------------------------------------------
    con_fechas = assign_reference_dates(inv)
    con_fechas.to_csv(DERIVED / "reference_dates.csv", index=False)
    print("origen de la fecha de referencia:")
    print(con_fechas["date_source"].value_counts().to_string())

    emparejados = con_fechas[con_fechas["date_source"] == "nearest_positive"]
    if len(emparejados):
        print("\ndistancia al positivo emparejado (km):")
        print(emparejados["match_km"].describe().to_string())

    usables = con_fechas[con_fechas["reference_date"].notna()].copy()
    usables["pre_index_ref"] = [
        _pre_index_desde_fecha(t, f)
        for t, f in zip(usables["times"], usables["reference_date"])
    ]
    usables = usables[usables["pre_index_ref"].notna()].reset_index(drop=True)
    print(f"\npatches con fecha y frame pre-evento: {len(usables)}")

    # ---- 2. clima ------------------------------------------------------------
    para_clima = usables.rename(columns={"reference_date": "event_date_ref"}).assign(
        event_date=lambda d: d["event_date_ref"]
    )
    plan, asignacion = build_query_plan(para_clima, resolution=0.25)
    print(f"consultas únicas: {len(plan)}")

    cacheado: dict[tuple[str, str], dict] = {}
    if CLIMATE_CACHE.exists():
        previo = pd.read_csv(CLIMATE_CACHE)
        for f in previo.itertuples(index=False):
            cacheado[(f.celda, str(f.fecha))] = {c: getattr(f, c) for c in CLIMATE_COLUMNS}
        print(f"reutilizadas de la caché: {len(cacheado)}")

    pendientes = [q for q in plan if q.key not in cacheado]
    print(f"por consultar: {len(pendientes)}")
    if pendientes:
        cliente = OpenMeteoClient()
        with ThreadPoolExecutor(max_workers=8) as pool:
            for q, res in zip(
                pendientes, tqdm(pool.map(cliente.fetch, pendientes), total=len(pendientes))
            ):
                cacheado[q.key] = res
        pd.DataFrame(
            [{"celda": c, "fecha": f, **v} for (c, f), v in sorted(cacheado.items())]
        ).to_csv(CLIMATE_CACHE, index=False)

    clima_por_patch = pd.DataFrame(
        [
            {"patch_id": pid, **cacheado[clave]}
            for pid, clave in asignacion.items()
            if clave in cacheado
        ]
    )
    cohorte = (
        usables.merge(clima_por_patch, on="patch_id", how="inner")
        .dropna(subset=list(CLIMATE_COLUMNS))
        .sort_values("patch_id")
        .reset_index(drop=True)
    )
    n = len(cohorte)
    print(f"\ncohorte final: {n} patches")
    print(cohorte["date_source"].value_counts().to_string())
    print(f"positivos (annotated): {int(cohorte['annotated'].sum())}")

    # ---- 3. caché extendida --------------------------------------------------
    spatial = np.lib.format.open_memmap(
        CACHE_PN / "spatial.npy", mode="w+", dtype=np.float16,
        shape=(n, len(SPATIAL_CHANNELS), 128, 128),
    )
    masks = np.lib.format.open_memmap(
        CACHE_PN / "masks.npy", mode="w+", dtype=np.uint8, shape=(n, 128, 128)
    )
    tareas = [
        (i, f.path, f.pre_index_ref) for i, f in enumerate(cohorte.itertuples(index=False))
    ]
    frames, fracciones = np.zeros(n, dtype=np.int16), np.zeros(n, dtype=np.float32)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for fila, tensor, mask, frame, frac in tqdm(
            pool.map(_procesar, tareas, chunksize=16), total=n
        ):
            spatial[fila], masks[fila] = tensor, mask
            frames[fila], fracciones[fila] = frame, frac
    spatial.flush()
    masks.flush()

    cohorte["cache_row"] = np.arange(n)
    cohorte["frame_used"] = frames
    cohorte["cloud_frac"] = fracciones
    columnas = [
        "patch_id", "cache_row", "inventory", "annotated", "official_split",
        "reference_date", "date_source", "match_km", "pre_index_ref", "frame_used",
        "cloud_frac", "positive_pixels", "lat", "lon", *CLIMATE_COLUMNS,
    ]
    cohorte[columnas].to_csv(CACHE_PN / "index.csv", index=False)

    print(f"\nescrito {CACHE_PN} ({spatial.nbytes / 1e9:.2f} GB)")
    utiles = cohorte[cohorte["cloud_frac"] <= 0.30]
    print(f"utilizables tras filtrar nubes: {len(utiles)}")
    print(
        f"  positivos {int(utiles['annotated'].sum())} | "
        f"negativos {int((~utiles['annotated'].astype(bool)).sum())}"
    )
    print("\ncontraste climático positivos vs negativos (mediana):")
    print(
        utiles.groupby("annotated")[list(CLIMATE_COLUMNS)].median().T.to_string()
    )


if __name__ == "__main__":
    main()
