#!/usr/bin/env python
"""Mide el corrimiento de dominio de Chosica ANTES de inferir nada.

Tres preguntas, en este orden:

  1. Normalizando con las estadísticas de train, ¿cuántos desvíos estándar se corre cada
     canal en Chosica? Es lo que la red recibe realmente en la entrada.
  2. ¿Ese corrimiento es grande o chico? La vara no es una intuición: son las cuatro
     regiones no vistas del protocolo leave-inventory-out, donde el F1 medido cae a
     0.48x el baseline trivial. Si Chosica se corre tanto como ellas, ya sabemos qué
     esperar; si se corre más, peor.
  3. ¿Cuánto de eso viene del clima, que a 25 km es un escalar por AOI?

Nunca se recalcula la normalización sobre Chosica: eso pondría todos los shifts en 0
por construcción y borraría el diagnóstico.

Uso:
  python scripts/10_chosica_domain_shift.py [--protocolo lio]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from huaicos.chosica.domain_shift import channel_shifts, outlier_fraction, shifts_dataframe
from huaicos.dataset.cache_dataset import NormStats
from huaicos.dataset.protocols import rows_by_split
from huaicos.features.tensor import CLIMATE_CHANNELS, SPATIAL_CHANNELS

RAIZ = Path(__file__).resolve().parents[1]
CACHE = RAIZ / "data" / "derived" / "cache"
CHOSICA = RAIZ / "data" / "derived" / "chosica"
RESULTADOS = RAIZ / "data" / "results"

BLOQUE = 256


def stats_por_canal(spatial: np.ndarray, filas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Media y desvío por canal sobre las filas pedidas, acumulando por bloques.

    Se recalculan en vez de leerlos de `norm_*.json` porque ese archivo guarda 0 y 1
    para NDVI/NDMI a propósito (quedan en escala física, §16), y con esos valores el
    corrimiento de esos dos canales no sería medible en sigmas.
    """
    n = len(SPATIAL_CHANNELS)
    suma = np.zeros(n, dtype=np.float64)
    suma_cuadrados = np.zeros(n, dtype=np.float64)
    total = 0
    for inicio in range(0, len(filas), BLOQUE):
        bloque = np.asarray(spatial[filas[inicio : inicio + BLOQUE]], dtype=np.float64)
        suma += bloque.sum(axis=(0, 2, 3))
        suma_cuadrados += (bloque**2).sum(axis=(0, 2, 3))
        total += bloque.shape[0] * bloque.shape[2] * bloque.shape[3]
    media = suma / total
    desvio = np.sqrt(np.maximum(suma_cuadrados / total - media**2, 0.0))
    return media, desvio


def media_chosica_por_canal(tabla: pd.DataFrame) -> np.ndarray:
    """Media de Chosica en el orden canónico de canales, sacada de la tabla ya calculada."""
    return tabla.set_index("channel").loc[list(SPATIAL_CHANNELS), "target_mean"].to_numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocolo", default="lio", choices=["lio", "official", "lio_rain"])
    args = ap.parse_args()

    patches = np.load(CHOSICA / "patches_spatial.npy")
    meta = pd.read_csv(CHOSICA / "patches_index.csv")
    print(f"Chosica: {patches.shape[0]} patches de {patches.shape[1]} canales")

    spatial = np.load(CACHE / "spatial.npy", mmap_mode="r")
    index = pd.read_csv(CACHE / "index.csv")
    filas = rows_by_split(index, args.protocolo)
    print(f"protocolo {args.protocolo}: train {len(filas['train'])} patches, "
          f"{index.loc[filas['train'], 'inventory'].nunique()} inventarios")

    media_train, desvio_train = stats_por_canal(spatial, filas["train"])

    # ---- 1. La tabla que pide el diagnóstico -----------------------------------------
    shifts = channel_shifts(
        patches, channels=SPATIAL_CHANNELS, train_mean=media_train, train_std=desvio_train
    )
    tabla = shifts_dataframe(shifts)
    tabla["frac_fuera_3sigma"] = [
        float(outlier_fraction(patches, train_mean=media_train, train_std=desvio_train)[
            SPATIAL_CHANNELS.index(c)
        ])
        for c in tabla["channel"]
    ]
    print("\n" + "=" * 92)
    print(f"CORRIMIENTO DE CHOSICA CONTRA TRAIN DE `{args.protocolo}` (empírico, 14 canales)")
    print("=" * 92)
    print(tabla.to_string(index=False, float_format=lambda v: f"{v:9.3f}"))
    print(f"\n|shift| mediano {tabla['shift_sigma'].abs().median():.2f} sigma | "
          f"máximo {tabla['shift_sigma'].abs().max():.2f} sigma "
          f"({tabla.iloc[0]['channel']}) | "
          f"canales con |shift| > 1 sigma: {int((tabla['shift_sigma'].abs() > 1).sum())}/14")

    # ---- 2. Contra las estadísticas que el modelo usa de verdad ----------------------
    for protocolo in ("official", args.protocolo):
        ruta = RESULTADOS / f"norm_{protocolo}.json"
        if not ruta.exists():
            continue
        norm = NormStats.load(ruta)
        fisicos = [c for c in SPATIAL_CHANNELS if norm.spatial_std[SPATIAL_CHANNELS.index(c)] == 1.0
                   and norm.spatial_mean[SPATIAL_CHANNELS.index(c)] == 0.0]
        usados = [c for c in SPATIAL_CHANNELS if c not in fisicos]
        idx = [SPATIAL_CHANNELS.index(c) for c in usados]
        s = channel_shifts(
            patches[:, idx],
            channels=tuple(usados),
            train_mean=norm.spatial_mean[idx],
            train_std=norm.spatial_std[idx],
        )
        t = shifts_dataframe(s)
        print(f"\n--- entrada real de la red normalizada con norm_{protocolo}.json "
              f"({', '.join(fisicos)} quedan en escala física) ---")
        print(t[["channel", "target_mean", "shift_sigma", "std_ratio"]].to_string(
            index=False, float_format=lambda v: f"{v:9.3f}"))
        t.insert(0, "referencia", f"norm_{protocolo}.json")
        t.to_csv(RESULTADOS / f"chosica_shift_norm_{protocolo}.csv", index=False)

    # ---- 3. Contra la norma publicada del dataset ------------------------------------
    import json

    ref = json.loads((RAIZ / "data" / "reference" / "norm.json").read_text())["s2"]
    canales_ref = tuple(ref["mean"].keys())
    idx = [SPATIAL_CHANNELS.index(c) for c in canales_ref]
    s_ref = shifts_dataframe(
        channel_shifts(
            patches[:, idx],
            channels=canales_ref,
            train_mean=[ref["mean"][c] for c in canales_ref],
            train_std=[ref["std"][c] for c in canales_ref],
        )
    )
    print("\n--- contra data/reference/norm.json (norma publicada, sobre los 15 frames "
          "incluidos los nublados) ---")
    print(s_ref[["channel", "train_mean", "train_std", "target_mean", "shift_sigma"]].to_string(
        index=False, float_format=lambda v: f"{v:9.1f}"))

    # ---- 4. La vara: las regiones no vistas donde el modelo ya fracasó ----------------
    inventarios = index.loc[filas["test"], "inventory"].unique()
    comparacion = []
    for inv in sorted(inventarios):
        r = index.index[(index["inventory"] == inv) & index.index.isin(filas["test"])].to_numpy()
        m, d = stats_por_canal(spatial, r)
        sh = np.abs((m - media_train) / desvio_train)
        comparacion.append(
            {"region": inv, "n_patches": len(r), "shift_mediano": float(np.median(sh)),
             "shift_max": float(sh.max()), "canales_sobre_1sigma": int((sh > 1).sum())}
        )
    sh_chosica = np.abs(tabla.set_index("channel").loc[list(SPATIAL_CHANNELS), "shift_sigma"].to_numpy())
    comparacion.append(
        {"region": "CHOSICA", "n_patches": len(patches),
         "shift_mediano": float(np.median(sh_chosica)), "shift_max": float(sh_chosica.max()),
         "canales_sobre_1sigma": int((sh_chosica > 1).sum())}
    )
    # ¿Y contra cada inventario de TRAIN por separado? Si Chosica queda cerca de alguno,
    # el problema es de cobertura del inventario y se arregla con datos; si queda lejos de
    # todos, agregar regiones parecidas no alcanza.
    for inv in sorted(index.loc[filas["train"], "inventory"].unique()):
        r = index.index[(index["inventory"] == inv) & index.index.isin(filas["train"])].to_numpy()
        m, d = stats_por_canal(spatial, r)
        sh = np.abs((media_chosica_por_canal(tabla) - m) / np.maximum(d, 1e-6))
        comparacion.append(
            {"region": f"train:{inv}", "n_patches": len(r), "shift_mediano": float(np.median(sh)),
             "shift_max": float(sh.max()), "canales_sobre_1sigma": int((sh > 1).sum())}
        )

    comp = pd.DataFrame(comparacion).sort_values("shift_mediano")
    print("\n" + "=" * 92)
    print("VARA DE COMPARACIÓN: corrimiento de las regiones NO VISTAS de test (F1 0.046 = "
          "0.48x el baseline)")
    print("=" * 92)
    print(comp.to_string(index=False, float_format=lambda v: f"{v:8.2f}"))

    # ---- 5. Clima --------------------------------------------------------------------
    clima_chosica = meta[list(CLIMATE_CHANNELS)].to_numpy(dtype=np.float64)
    clima_train = index.loc[filas["train"], list(CLIMATE_CHANNELS)].to_numpy(dtype=np.float64)
    s_clima = shifts_dataframe(
        channel_shifts(
            clima_chosica,
            channels=CLIMATE_CHANNELS,
            train_mean=np.nanmean(clima_train, axis=0),
            train_std=np.nanstd(clima_train, axis=0),
        )
    )
    print("\n--- canales climáticos (recordar: 1 sola celda ERA5 para los 12.8 km del AOI) ---")
    print(s_clima.to_string(index=False, float_format=lambda v: f"{v:9.3f}"))

    RESULTADOS.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(RESULTADOS / "chosica_domain_shift.csv", index=False)
    comp.to_csv(RESULTADOS / "chosica_region_shift.csv", index=False)
    s_clima.to_csv(RESULTADOS / "chosica_climate_shift.csv", index=False)
    print(f"\nescrito en {RESULTADOS}")


if __name__ == "__main__":
    main()
