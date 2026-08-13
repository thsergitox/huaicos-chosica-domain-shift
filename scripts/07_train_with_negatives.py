#!/usr/bin/env python
"""Ablación A vs B incorporando los negativos con control emparejado.

Diferencia con `04_train_ablation.py`: usa la caché `cache_pn/`, que agrega los patches
no anotados. Ahora existe varianza de etiqueta **a nivel patch**, así que el clima tiene
trabajo discriminante real que hacer — cosa imposible cuando el 100 % de los patches
tuvo evento.

Uso:
  python scripts/07_train_with_negatives.py [--epochs N] [--protocols lio,official]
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
CACHE = RAIZ / "data" / "derived" / "cache_pn"
RESULTADOS = RAIZ / "data" / "results"

MODELOS = (("A_sin_clima", False), ("B_con_clima", True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--protocols", default="lio")
    args = parser.parse_args()

    RESULTADOS.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)

    spatial = np.load(CACHE / "spatial.npy", mmap_mode="r")
    masks = np.load(CACHE / "masks.npy", mmap_mode="r")
    index = pd.read_csv(CACHE / "index.csv")
    climate = index[list(CLIMATE_CHANNELS)].to_numpy(dtype=np.float32)

    print(f"caché con negativos: {spatial.shape}", flush=True)
    print(
        f"  positivos {int(index['annotated'].sum())} | "
        f"negativos {int((~index['annotated'].astype(bool)).sum())}",
        flush=True,
    )

    resumen = []
    for protocolo in args.protocols.split(","):
        filas = rows_by_split(index, protocolo)
        print(f"\n{'=' * 72}\nPROTOCOLO {protocolo} (con negativos)", flush=True)
        for nombre, r in filas.items():
            sub = index.loc[r]
            pos = int(sub["annotated"].sum())
            print(
                f"  {nombre:6s} {len(r):5d} patches | pos {pos:5d} neg {len(r) - pos:5d} "
                f"| {sub['inventory'].nunique():2d} inventarios "
                f"| frac. positiva {sub['positive_pixels'].sum() / (len(r) * 16384):.4f}",
                flush=True,
            )
        if min(len(r) for r in filas.values()) == 0:
            print("  split vacío: se omite", flush=True)
            continue

        norm = NormStats.from_train(spatial, climate, rows=filas["train"])
        norm.save(RESULTADOS / f"norm_pn_{protocolo}.json")

        for etiqueta, usa_clima in MODELOS:
            n_canales = len(SPATIAL_CHANNELS) + (len(CLIMATE_CHANNELS) if usa_clima else 0)
            comun = dict(norm=norm, use_climate=usa_clima)
            cfg = RunConfig(
                name=f"pn/{protocolo}/{etiqueta}",
                in_channels=n_canales,
                base=args.base,
                batch_size=args.batch_size,
                epochs=args.epochs,
            )
            print(f"\n--- {cfg.name} ({n_canales} canales) ---", flush=True)
            resultado = train_run(
                cfg,
                HuaicoDataset(spatial, masks, climate, rows=filas["train"], augment=True, **comun),
                HuaicoDataset(spatial, masks, climate, rows=filas["val"], **comun),
                HuaicoDataset(spatial, masks, climate, rows=filas["test"], **comun),
                device=device,
                weights_path=RESULTADOS / f"best_pn_{protocolo}_{etiqueta}.pt",
            )
            resultado.save(RESULTADOS / f"run_pn_{protocolo}_{etiqueta}.json")
            print(
                f"  mejor época {resultado.best_epoch} | umbral {resultado.threshold:.2f} | "
                f"{resultado.seconds:.0f}s",
                flush=True,
            )
            print(f"  TEST  {_fmt(resultado.test_metrics)}", flush=True)
            resumen.append(
                {
                    "protocolo": f"{protocolo}_con_negativos",
                    "modelo": etiqueta,
                    "canales": n_canales,
                    "umbral": round(resultado.threshold, 3),
                    "epoca": resultado.best_epoch,
                    **{f"test_{k}": round(v, 4) for k, v in resultado.test_metrics.items()},
                    **{f"val_{k}": round(v, 4) for k, v in resultado.val_metrics.items()},
                }
            )
            pd.DataFrame(resumen).to_csv(
                RESULTADOS / "ablation_summary_negatives.csv", index=False
            )

    df = pd.DataFrame(resumen)
    print(f"\n{'=' * 72}\nRESUMEN CON NEGATIVOS\n", flush=True)
    print(
        df[
            ["protocolo", "modelo", "test_iou", "test_f1",
             "test_precision", "test_recall", "test_ap"]
        ].to_string(index=False),
        flush=True,
    )


def _fmt(m: dict) -> str:
    return " ".join(f"{k}={m[k]:.4f}" for k in ("iou", "f1", "precision", "recall", "ap"))


if __name__ == "__main__":
    main()
