#!/usr/bin/env python
"""Mide las opciones de adaptación de dominio en vez de opinar sobre ellas.

En Chosica no hay etiquetas, así que ahí ninguna opción se puede evaluar. Pero las
cuatro regiones de test de leave-inventory-out **son regiones no vistas con etiquetas**:
son el laboratorio donde medir qué recupera cada estrategia antes de gastar plata en
etiquetar Chosica.

  Exp 1  Normalización por región, sin reentrenar. Coste cero, no necesita etiquetas.
         Se compara contra normalizar con train (lo que se hace hoy) y contra
         normalización por patch. El umbral se elige en VAL bajo cada estrategia.
  Exp 2  Fine-tuning con k etiquetas locales, k = 5..50 patches de la propia región.
         Da la curva de aprendizaje que responde "cuántas etiquetas hacen falta".
         Se evalúa siempre sobre los patches de la región que NO se usaron.

Uso:
  python scripts/13_adaptacion_dominio.py [--epocas-ft 20] [--semillas 3]
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from huaicos.dataset.cache_dataset import NORM_PHYSICAL, HuaicoDataset, NormStats
from huaicos.dataset.protocols import rows_by_split
from huaicos.features.tensor import CLIMATE_CHANNELS, SPATIAL_CHANNELS
from huaicos.models.unet import UNet2D
from huaicos.training.loss import BCEDiceLoss
from huaicos.training.metrics import SegmentationMetrics, pick_best_threshold
from huaicos.training.loop import evaluate

RAIZ = Path(__file__).resolve().parents[1]
CACHE = RAIZ / "data" / "derived" / "cache"
RESULTADOS = RAIZ / "data" / "results"

# La adaptación se mide sobre el modelo de sólo imagen: en `lio` el canal climático es
# prácticamente una constante por región, y meterlo en un experimento de adaptación
# **por región** confundiría la señal con un identificador de región.
MODELO = "A_sin_clima"
PRESUPUESTOS = (0, 5, 10, 25, 50)


def norm_desde(spatial: np.ndarray, climate: np.ndarray, filas: np.ndarray) -> NormStats:
    """Estadísticas calculadas sobre las filas dadas, con la misma convención que train."""
    return NormStats.from_train(spatial, climate, rows=filas)


def norm_por_patch(x: np.ndarray) -> np.ndarray:
    """Z-score de cada patch con sus propias estadísticas, canal por canal.

    NDVI y NDMI quedan intactos: ya están acotados en [-1, 1] y normalizarlos por patch
    borraría justamente el contraste de vegetación que distingue una ladera de otra.
    """
    fisicos = [SPATIAL_CHANNELS.index(c) for c in NORM_PHYSICAL]
    media = x.mean(axis=(2, 3), keepdims=True)
    desvio = np.maximum(x.std(axis=(2, 3), keepdims=True), 1e-3)
    z = (x - media) / desvio
    z[:, fisicos] = x[:, fisicos]
    return z


def probabilidades(modelo, x: np.ndarray, device, *, lote: int = 8) -> np.ndarray:
    salida = []
    with torch.no_grad():
        for i in range(0, len(x), lote):
            t = torch.from_numpy(np.ascontiguousarray(x[i : i + lote], dtype=np.float32)).to(device)
            salida.append(torch.sigmoid(modelo(t).float()).cpu().numpy())
    return np.concatenate(salida)[:, 0]


def cargar_modelo(device):
    modelo = UNet2D(in_channels=len(SPATIAL_CHANNELS)).to(device)
    modelo.load_state_dict(torch.load(RESULTADOS / f"best_lio_{MODELO}.pt", map_location=device))
    return modelo


def normalizar(bruto: np.ndarray, estrategia: str, norm_train: NormStats, stats_region) -> np.ndarray:
    if estrategia == "train":
        media, desvio = norm_train.spatial_mean, norm_train.spatial_std
    elif estrategia == "region":
        media, desvio = stats_region
    elif estrategia == "patch":
        return norm_por_patch(bruto)
    else:
        raise ValueError(estrategia)
    return (bruto - media[None, :, None, None]) / desvio[None, :, None, None]


def f1_trivial(verdad: np.ndarray) -> float:
    """F1 de predecir TODO positivo: la vara que hay que superar para servir de algo."""
    p = float(verdad.mean())
    return 2 * p / (1 + p) if p else 0.0


def experimento_normalizacion(spatial, masks, climate, index, filas, device) -> pd.DataFrame:
    modelo = cargar_modelo(device)
    modelo.eval()
    norm_train = NormStats.load(RESULTADOS / "norm_lio.json")

    def bloque(r):
        return np.asarray(spatial[r], dtype=np.float32), np.asarray(masks[r], dtype=np.uint8)

    x_val, y_val = bloque(filas["val"])
    x_test, y_test = bloque(filas["test"])
    inv_val = index.loc[filas["val"], "inventory"].to_numpy()
    inv_test = index.loc[filas["test"], "inventory"].to_numpy()

    filas_salida = []
    for estrategia in ("train", "region", "patch"):
        # Las estadísticas por región salen de los patches de esa región SIN mirar sus
        # etiquetas: es lo que se podría hacer en Chosica.
        def aplicar(x, inv):
            if estrategia != "region":
                return normalizar(x, estrategia, norm_train, None)
            salida = np.empty_like(x)
            for r in np.unique(inv):
                m = inv == r
                media = x[m].mean(axis=(0, 2, 3))
                desvio = np.maximum(x[m].std(axis=(0, 2, 3)), 1e-3)
                for c in NORM_PHYSICAL:
                    i = SPATIAL_CHANNELS.index(c)
                    media[i], desvio[i] = 0.0, 1.0
                salida[m] = (x[m] - media[None, :, None, None]) / desvio[None, :, None, None]
            return salida

        p_val = probabilidades(modelo, aplicar(x_val, inv_val), device)
        umbral, _ = pick_best_threshold(p_val.ravel(), y_val.ravel(), metric="f1")
        p_test = probabilidades(modelo, aplicar(x_test, inv_test), device)
        m = SegmentationMetrics().update(p_test, y_test).compute(threshold=umbral)
        base = f1_trivial(y_test)
        filas_salida.append(
            {"estrategia": estrategia, "umbral_de_val": round(umbral, 3),
             "f1": m["f1"], "iou": m["iou"], "precision": m["precision"], "recall": m["recall"],
             "ap": m["ap"], "f1_baseline_trivial": base, "razon_f1": m["f1"] / base,
             "razon_ap": m["ap"] / m["positive_rate"]}
        )
        for r in np.unique(inv_test):
            sel = inv_test == r
            mr = SegmentationMetrics().update(p_test[sel], y_test[sel]).compute(threshold=umbral)
            filas_salida[-1][f"ap_{r}"] = mr["ap"]
    return pd.DataFrame(filas_salida)


def afinar(modelo, x, y, device, *, epocas: int, lr: float) -> None:
    criterio = BCEDiceLoss(dice_weight=0.5, pos_weight=10.0).to(device)
    opt = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=1e-4)
    tx = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    ty = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32)).unsqueeze(1)
    modelo.train()
    for _ in range(epocas):
        orden = torch.randperm(len(tx))
        for i in range(0, len(tx), 4):
            idx = orden[i : i + 4]
            opt.zero_grad(set_to_none=True)
            perdida = criterio(modelo(tx[idx].to(device)), ty[idx].to(device))
            perdida.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            opt.step()
    modelo.eval()


def experimento_finetuning(spatial, masks, index, filas, device, *, epocas: int, semillas: int):
    norm_train = NormStats.load(RESULTADOS / "norm_lio.json")
    inv_test = index.loc[filas["test"], "inventory"].to_numpy()
    resultados = []

    for region in sorted(np.unique(inv_test)):
        r = filas["test"][inv_test == region]
        bruto = np.asarray(spatial[r], dtype=np.float32)
        x = normalizar(bruto, "train", norm_train, None)
        y = np.asarray(masks[r], dtype=np.uint8)
        print(f"\n  {region}: {len(r)} patches, {y.mean() * 100:.2f} % positivos", flush=True)

        for k in PRESUPUESTOS:
            if k >= len(r) - 10:
                continue
            for semilla in range(1 if k == 0 else semillas):
                rng = np.random.default_rng((7, k, semilla))
                elegidos = rng.choice(len(r), size=k, replace=False) if k else np.array([], dtype=int)
                resto = np.setdiff1d(np.arange(len(r)), elegidos)

                modelo = cargar_modelo(device)
                modelo.eval()
                if k:
                    afinar(modelo, x[elegidos], y[elegidos], device, epocas=epocas, lr=1e-4)

                p = probabilidades(modelo, x[resto], device)
                # Con k etiquetas locales, ese mismo puñado es lo único disponible para
                # fijar el umbral. Es optimista y se declara: el AP no depende del umbral.
                if k:
                    p_k = probabilidades(modelo, x[elegidos], device)
                    umbral, _ = pick_best_threshold(p_k.ravel(), y[elegidos].ravel(), metric="f1")
                else:
                    umbral = 0.5
                m = SegmentationMetrics().update(p, y[resto]).compute(threshold=umbral)
                resultados.append(
                    {"region": region, "k_etiquetas": k, "semilla": semilla,
                     "n_evaluados": len(resto), "umbral": round(umbral, 3),
                     "f1": m["f1"], "ap": m["ap"],
                     "f1_baseline_trivial": f1_trivial(y[resto]),
                     "razon_f1": m["f1"] / max(f1_trivial(y[resto]), 1e-9),
                     "razon_ap": m["ap"] / max(m["positive_rate"], 1e-9)}
                )
            hechos = [d for d in resultados if d["region"] == region and d["k_etiquetas"] == k]
            print(f"    k={k:3d}  AP {np.mean([d['ap'] for d in hechos]):.4f}  "
                  f"F1 {np.mean([d['f1'] for d in hechos]):.4f}  "
                  f"razón AP {np.mean([d['razon_ap'] for d in hechos]):.2f}x", flush=True)
    return pd.DataFrame(resultados)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epocas-ft", type=int, default=20)
    ap.add_argument("--semillas", type=int, default=3)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spatial = np.load(CACHE / "spatial.npy", mmap_mode="r")
    masks = np.load(CACHE / "masks.npy", mmap_mode="r")
    index = pd.read_csv(CACHE / "index.csv")
    climate = index[list(CLIMATE_CHANNELS)].to_numpy(dtype=np.float32)
    filas = rows_by_split(index, "lio")
    print(f"device {device} | test {len(filas['test'])} patches de "
          f"{index.loc[filas['test'], 'inventory'].nunique()} regiones no vistas")

    inicio = time.time()
    print("\n" + "=" * 88)
    print("EXP 1 — NORMALIZACIÓN POR REGIÓN, SIN REENTRENAR (no necesita etiquetas)")
    print("=" * 88)
    tabla1 = experimento_normalizacion(spatial, masks, climate, index, filas, device)
    print(tabla1.to_string(index=False, float_format=lambda v: f"{v:8.4f}"))
    tabla1.to_csv(RESULTADOS / "chosica_adaptacion_normalizacion.csv", index=False)

    print("\n" + "=" * 88)
    print(f"EXP 2 — FINE-TUNING CON k ETIQUETAS LOCALES ({args.epocas_ft} épocas, "
          f"{args.semillas} semillas)")
    print("=" * 88)
    tabla2 = experimento_finetuning(
        spatial, masks, index, filas, device, epocas=args.epocas_ft, semillas=args.semillas
    )
    resumen = (
        tabla2.groupby("k_etiquetas")[["ap", "f1", "razon_ap", "razon_f1"]]
        .mean()
        .reset_index()
    )
    print("\npromedio sobre las 4 regiones no vistas:")
    print(resumen.to_string(index=False, float_format=lambda v: f"{v:8.4f}"))
    tabla2.to_csv(RESULTADOS / "chosica_adaptacion_finetuning.csv", index=False)

    print(f"\n{time.time() - inicio:.0f} s | escrito en {RESULTADOS}")


if __name__ == "__main__":
    main()
