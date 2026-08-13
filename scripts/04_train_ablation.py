#!/usr/bin/env python
"""Ablación A (sin clima) vs B (con clima) bajo los dos protocolos de partición.

  protocolo `official`  split publicado de S12LS-LD — comparable con el benchmark,
                        pero train y test comparten región.
  protocolo `lio`       leave-inventory-out — regiones enteras fuera del train.
                        **De acá sale la conclusión sobre el aporte del clima.**

Uso:
  python scripts/04_train_ablation.py [--epochs N] [--base N] [--protocols official,lio]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from huaicos.dataset.cache_dataset import HuaicoDataset, NormStats
from huaicos.dataset.protocols import CLOUD_MAX, rows_by_split
from huaicos.features.tensor import CLIMATE_CHANNELS, SPATIAL_CHANNELS
from huaicos.training.loop import RunConfig, train_run

RAIZ = Path(__file__).resolve().parents[1]
RESULTADOS = RAIZ / "data" / "results"

MODELOS = (("A_sin_clima", False), ("B_con_clima", True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--protocols", default="official,lio")
    parser.add_argument(
        "--cache",
        default="cache",
        help="subdirectorio de data/derived con la caché a usar; `cache_post` corre el "
        "experimento de control con el frame post-evento",
    )
    parser.add_argument(
        "--tag",
        default="",
        help="sufijo de los archivos de salida, para no pisar la corrida principal",
    )
    args = parser.parse_args()
    cache = RAIZ / "data" / "derived" / args.cache
    tag = args.tag or ("" if args.cache == "cache" else f"_{args.cache}")

    RESULTADOS.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)

    spatial = np.load(cache / "spatial.npy", mmap_mode="r")
    masks = np.load(cache / "masks.npy", mmap_mode="r")
    index = pd.read_csv(cache / "index.csv")
    climate = index[list(CLIMATE_CHANNELS)].to_numpy(dtype=np.float32)

    print(f"caché {cache.name}: {spatial.shape}, {len(index)} patches", flush=True)
    print(
        f"descartados por nubes (>{CLOUD_MAX}): "
        f"{int((index['cloud_frac'] > CLOUD_MAX).sum())}",
        flush=True,
    )

    resumen = []
    for protocolo in args.protocols.split(","):
        filas = rows_by_split(index, protocolo)
        print(f"\n{'=' * 72}\nPROTOCOLO {protocolo}", flush=True)
        for nombre, r in filas.items():
            sub = index.loc[r]
            print(
                f"  {nombre:6s} {len(r):5d} patches | {sub['inventory'].nunique():2d} inventarios "
                f"| frac. positiva {sub['positive_pixels'].sum() / (len(r) * 16384):.4f}",
                flush=True,
            )
        if min(len(r) for r in filas.values()) == 0:
            print("  split vacío: se omite este protocolo", flush=True)
            continue

        # Estadísticas de normalización con las filas de TRAIN de este protocolo (§15).
        norm = NormStats.from_train(spatial, climate, rows=filas["train"])
        norm.save(RESULTADOS / f"norm_{protocolo}{tag}.json")

        for etiqueta, usa_clima in MODELOS:
            n_canales = len(SPATIAL_CHANNELS) + (len(CLIMATE_CHANNELS) if usa_clima else 0)
            comun = dict(norm=norm, use_climate=usa_clima)
            train_ds = HuaicoDataset(
                spatial, masks, climate, rows=filas["train"], augment=True, **comun
            )
            val_ds = HuaicoDataset(spatial, masks, climate, rows=filas["val"], **comun)
            test_ds = HuaicoDataset(spatial, masks, climate, rows=filas["test"], **comun)

            cfg = RunConfig(
                name=f"{protocolo}/{etiqueta}",
                in_channels=n_canales,
                base=args.base,
                batch_size=args.batch_size,
                epochs=args.epochs,
            )
            print(f"\n--- {cfg.name} ({n_canales} canales) ---", flush=True)
            resultado = train_run(
                cfg,
                train_ds,
                val_ds,
                test_ds,
                device=device,
                weights_path=RESULTADOS / f"best_{protocolo}_{etiqueta}{tag}.pt",
            )
            resultado.save(RESULTADOS / f"run_{protocolo}_{etiqueta}{tag}.json")

            print(
                f"  mejor época {resultado.best_epoch} | umbral {resultado.threshold:.2f} | "
                f"{resultado.seconds:.0f}s",
                flush=True,
            )
            print(f"  VAL   {_fmt(resultado.val_metrics)}", flush=True)
            print(f"  TEST  {_fmt(resultado.test_metrics)}", flush=True)
            resumen.append(
                {
                    "protocolo": protocolo,
                    "modelo": etiqueta,
                    "canales": n_canales,
                    "umbral": round(resultado.threshold, 3),
                    "epoca": resultado.best_epoch,
                    "segundos": round(resultado.seconds),
                    **{f"test_{k}": round(v, 4) for k, v in resultado.test_metrics.items()},
                    **{f"val_{k}": round(v, 4) for k, v in resultado.val_metrics.items()},
                }
            )
            pd.DataFrame(resumen).to_csv(RESULTADOS / f"ablation_summary{tag}.csv", index=False)

    df = pd.DataFrame(resumen)
    print(f"\n{'=' * 72}\nRESUMEN\n", flush=True)
    columnas = [
        "protocolo", "modelo", "test_iou", "test_f1",
        "test_precision", "test_recall", "test_ap",
    ]
    print(df[columnas].to_string(index=False), flush=True)
    print(f"\nescrito {RESULTADOS / f'ablation_summary{tag}.csv'}", flush=True)


def _fmt(m: dict) -> str:
    return " ".join(f"{k}={m[k]:.4f}" for k in ("iou", "f1", "precision", "recall", "ap"))


if __name__ == "__main__":
    main()
