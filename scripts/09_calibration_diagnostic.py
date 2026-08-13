#!/usr/bin/env python
"""Descompone el F1 en error de discriminación vs. error de calibración del umbral.

En el protocolo leave-region-out, `val` y `test` tienen densidades de deslizamiento muy
distintas (0.96 % vs 5.09 %: 5.3x), así que todo umbral elegido en validación sale
descalibrado para test. Eso hunde el F1 sin que el modelo sea peor.

Este script mide cuánto pesa cada cosa comparando:
  - F1 con el umbral elegido en VALIDACIÓN  -> el resultado reportable
  - F1 con el umbral óptimo del propio TEST -> techo alcanzable con calibración perfecta

⚠️ El F1 del umbral-oráculo NO es un resultado válido: usa la etiqueta de test para
elegir un hiperparámetro. Sirve **sólo** como diagnóstico, para separar cuánto del hueco
es calibración. Nunca reportarlo como rendimiento.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from huaicos.dataset.cache_dataset import HuaicoDataset, NormStats
from huaicos.dataset.protocols import rows_by_split
from huaicos.features.tensor import CLIMATE_CHANNELS, SPATIAL_CHANNELS
from huaicos.models.unet import UNet2D
from huaicos.training.loop import evaluate
from huaicos.training.metrics import (
    SegmentationMetrics,
    pick_best_threshold,
    threshold_at_predicted_rate,
)
from torch.utils.data import DataLoader

RAIZ = Path(__file__).resolve().parents[1]
RESULTADOS = RAIZ / "data" / "results"

# (etiqueta, carpeta de caché, protocolo, prefijo de los artefactos)
CORRIDAS = [
    ("oficial", "cache", "official", "official"),
    ("leave-region-out", "cache", "lio", "lio"),
    ("leave-region-out + negativos", "cache_pn", "lio", "pn_lio"),
    ("leave-region-out sólo lluvia", "cache", "lio_rain", "lio_rain"),
]


def diagnosticar(cache: str, protocolo: str, prefijo: str, modelo: str) -> dict | None:
    pesos = RESULTADOS / f"best_{prefijo}_{modelo}.pt"
    norm_path = RESULTADOS / f"norm_{'pn_lio' if prefijo == 'pn_lio' else protocolo}.json"
    run_path = RESULTADOS / f"run_{prefijo}_{modelo}.json"
    if not (pesos.exists() and norm_path.exists() and run_path.exists()):
        return None

    base = RAIZ / "data" / "derived" / cache
    spatial = np.load(base / "spatial.npy", mmap_mode="r")
    masks = np.load(base / "masks.npy", mmap_mode="r")
    idx = pd.read_csv(base / "index.csv")
    climate = idx[list(CLIMATE_CHANNELS)].to_numpy(dtype=np.float32)

    usa_clima = modelo.startswith("B_")
    n_canales = len(SPATIAL_CHANNELS) + (len(CLIMATE_CHANNELS) if usa_clima else 0)
    filas = rows_by_split(idx, protocolo)["test"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    red = UNet2D(in_channels=n_canales, base=32).to(device)
    red.load_state_dict(torch.load(pesos, map_location=device))

    ds = HuaicoDataset(
        spatial, masks, climate,
        rows=filas, norm=NormStats.load(norm_path), use_climate=usa_clima,
    )
    prob, verdad = evaluate(red, DataLoader(ds, batch_size=8, num_workers=4), device, amp=True)

    m = SegmentationMetrics().update(prob, verdad)

    # Criterio 1: el que se usó — maximizar F1 en validación.
    umbral_val = json.loads(run_path.read_text())["threshold"]
    con_val = m.compute(threshold=umbral_val)

    # Criterio 2: fijar la tasa de positivos predicha a la prevalencia de TRAIN.
    # No usa etiquetas de test ni de val: es el único aplicable a Chosica.
    prev_train = float(np.asarray(masks[rows_by_split(idx, protocolo)["train"]]).mean())
    umbral_tasa = threshold_at_predicted_rate(prob, target_rate=prev_train)
    con_tasa = m.compute(threshold=umbral_tasa)

    # Criterio 3: óptimo del propio test. DIAGNÓSTICO, no reportable.
    umbral_oraculo, f1_oraculo = pick_best_threshold(prob, verdad, metric="f1")

    p = float(verdad.mean())
    f1_base = 2 * p / (p + 1)
    return {
        "modelo": "A sin clima" if modelo.startswith("A_") else "B con clima",
        "pos_train_%": round(100 * prev_train, 2),
        "pos_test_%": round(100 * p, 2),
        "umbral_val": round(umbral_val, 2),
        "F1_val": round(float(con_val["f1"]), 4),
        "umbral_tasa": round(umbral_tasa, 2),
        "F1_tasa": round(float(con_tasa["f1"]), 4),
        "umbral_oraculo": round(umbral_oraculo, 2),
        "F1_oraculo": round(float(f1_oraculo), 4),
        "hueco_val": round(float(f1_oraculo - con_val["f1"]), 4),
        "hueco_tasa": round(float(f1_oraculo - con_tasa["f1"]), 4),
        "AP": round(float(con_val["ap"]), 4),
        "F1_base": round(f1_base, 4),
        "F1_val_x_base": round(float(con_val["f1"]) / f1_base, 2),
        "F1_tasa_x_base": round(float(con_tasa["f1"]) / f1_base, 2),
        "F1_orac_x_base": round(float(f1_oraculo) / f1_base, 2),
        "AP_x_base": round(float(con_val["ap"]) / p, 2),
    }


def main() -> None:
    filas = []
    for etiqueta, cache, protocolo, prefijo in CORRIDAS:
        for modelo in ("A_sin_clima", "B_con_clima"):
            r = diagnosticar(cache, protocolo, prefijo, modelo)
            if r:
                filas.append({"protocolo": etiqueta, **r})
                print(f"  ok: {etiqueta} / {r['modelo']}", flush=True)

    if not filas:
        sys.exit("no hay pesos guardados todavía")

    df = pd.DataFrame(filas)
    df.to_csv(RESULTADOS / "calibration_diagnostic.csv", index=False)
    print("\n" + df.to_string(index=False))
    print(
        "\n`F1_oraculo` usa la etiqueta de test para elegir el umbral: es DIAGNÓSTICO, "
        "no un resultado.\n`hueco_calibracion` = cuánto F1 se pierde por elegir el umbral "
        "en un `val` con densidad distinta."
    )


if __name__ == "__main__":
    main()
