#!/usr/bin/env python
"""Extrae las features climáticas antecedentes para los patches con fecha de evento.

Deduplica por (celda climática, fecha) y cachea en disco: reintentar es gratis.

Salidas:
  data/derived/climate_cache.csv     una fila por consulta única
  data/derived/climate_features.csv  una fila por patch_id
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from huaicos.climate.openmeteo import (
    CLIMATE_COLUMNS,
    OpenMeteoClient,
    build_query_plan,
)

RAIZ = Path(__file__).resolve().parents[1]
DERIVED = RAIZ / "data" / "derived"
CACHE = DERIVED / "climate_cache.csv"
SALIDA = DERIVED / "climate_features.csv"

HILOS = 8


def main() -> None:
    inv = pd.read_csv(DERIVED / "inventory.csv")
    plan, asignacion = build_query_plan(inv, resolution=0.25)
    print(f"patches con fecha de evento: {len(asignacion)}")
    print(f"consultas únicas tras deduplicar: {len(plan)}")

    cacheado: dict[tuple[str, str], dict] = {}
    if CACHE.exists():
        df_cache = pd.read_csv(CACHE)
        for fila in df_cache.itertuples(index=False):
            cacheado[(fila.celda, str(fila.fecha))] = {
                c: getattr(fila, c) for c in CLIMATE_COLUMNS
            }
        print(f"cacheadas de una corrida previa: {len(cacheado)}")

    pendientes = [q for q in plan if q.key not in cacheado]
    print(f"por consultar: {len(pendientes)}")

    if pendientes:
        cliente = OpenMeteoClient()
        with ThreadPoolExecutor(max_workers=HILOS) as pool:
            resultados = list(
                tqdm(pool.map(cliente.fetch, pendientes), total=len(pendientes))
            )
        for q, res in zip(pendientes, resultados):
            cacheado[q.key] = res

        filas_cache = [
            {"celda": celda, "fecha": fecha, **vals}
            for (celda, fecha), vals in sorted(cacheado.items())
        ]
        pd.DataFrame(filas_cache).to_csv(CACHE, index=False)
        print(f"cache escrita: {CACHE}")

    filas = [
        {"patch_id": patch_id, **cacheado[clave]}
        for patch_id, clave in asignacion.items()
        if clave in cacheado
    ]
    df = pd.DataFrame(filas).sort_values("patch_id").reset_index(drop=True)
    df.to_csv(SALIDA, index=False)

    print(f"\nescrito {SALIDA} ({len(df)} filas)")
    print("\ncompletitud y estadística de las features:")
    resumen = df[list(CLIMATE_COLUMNS)].describe().T
    resumen["nan"] = df[list(CLIMATE_COLUMNS)].isna().sum()
    print(resumen[["count", "nan", "mean", "std", "min", "50%", "max"]].to_string())


if __name__ == "__main__":
    main()
