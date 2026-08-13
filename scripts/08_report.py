#!/usr/bin/env python
"""Formatea los resultados de las ablaciones como Markdown para la documentación.

Salida: docs/resultados.md — tabla comparativa, delta B−A por protocolo, y el contexto
del benchmark publicado.
"""

import json
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
RESULTADOS = RAIZ / "data" / "results"
SALIDA = RAIZ / "docs" / "resultados.md"

METRICAS = ("iou", "f1", "precision", "recall", "ap")

BENCHMARK = {
    "ConvGRU": (0.53, 0.67, 0.59, 0.42, 0.61),
    "U-TAE": (0.41, 0.86, 0.55, 0.38, 0.69),
    "Unet3D": (0.52, 0.68, 0.59, 0.42, 0.63),
    "U-ConvLSTM": (0.55, 0.73, 0.63, 0.46, 0.67),
}

ETIQUETAS = {
    "official": "Split oficial (comparte las 13 regiones)",
    "lio": "Región no vista (contaminado: 63 % sismos en val)",
    "lio_con_negativos": "Región no vista + negativos emparejados",
    "lio_rain": "Región no vista, SÓLO eventos por lluvia (limpio)",
}


def cargar() -> pd.DataFrame:
    """Reconstruye el resumen desde los `run_*.json`, uno por corrida.

    No se leen los `ablation_summary*.csv`: cada invocación de `04_train_ablation.py`
    los sobrescribe con sólo sus propias corridas, así que correr un protocolo nuevo
    borraba los resultados anteriores. Los `run_*.json` son la fuente de verdad porque
    hay uno por corrida y nunca se pisan entre sí.
    """
    filas = []
    for ruta in sorted(RESULTADOS.glob("run_*.json")):
        d = json.loads(ruta.read_text())
        nombre = ruta.stem.removeprefix("run_")
        modelo = "A_sin_clima" if "A_sin_clima" in nombre else "B_con_clima"
        protocolo = nombre.replace(f"_{modelo}", "")
        if protocolo.startswith("pn_"):
            protocolo = protocolo.removeprefix("pn_") + "_con_negativos"
        filas.append(
            {
                "protocolo": protocolo,
                "modelo": modelo,
                "canales": d["config"]["in_channels"],
                "umbral": d["threshold"],
                "epoca": d["best_epoch"],
                "epocas_corridas": len(d["history"]),
                **{f"test_{k}": v for k, v in d["test_metrics"].items()},
                **{f"val_{k}": v for k, v in d["val_metrics"].items()},
            }
        )
    if not filas:
        sys.exit("no hay resultados todavía")

    orden = ["official", "lio", "lio_con_negativos", "lio_rain"]
    df = pd.DataFrame(filas)
    df["_o"] = df.protocolo.map({p: i for i, p in enumerate(orden)}).fillna(99)
    return df.sort_values(["_o", "modelo"]).drop(columns="_o").reset_index(drop=True)


def tabla_principal(df: pd.DataFrame) -> list[str]:
    filas = ["| Protocolo | Modelo | Canales | IoU | F1 | Precision | Recall | AP | Época |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for fila in df.itertuples(index=False):
        filas.append(
            f"| {ETIQUETAS.get(fila.protocolo, fila.protocolo)} "
            f"| {'A sin clima' if 'A_' in fila.modelo else 'B con clima'} "
            f"| {fila.canales} | {fila.test_iou:.4f} | {fila.test_f1:.4f} "
            f"| {fila.test_precision:.4f} | {fila.test_recall:.4f} | {fila.test_ap:.4f} "
            f"| {fila.epoca} |"
        )
    return filas


def tabla_delta(df: pd.DataFrame) -> list[str]:
    """Δ B−A separando la métrica libre de umbral de las que no lo son.

    F1 e IoU dependen del umbral, y el umbral se elige en validación. Si Δ F1 es mucho
    mayor que Δ AP, la ganancia viene de **calibración** y no de mejor discriminación:
    reportar sólo el Δ F1 exagera el aporte del clima.
    """
    filas = [
        "| Protocolo | AP: A → B | Δ AP **relativo** | Δ F1 | umbral A → B | Lectura |",
        "|---|:-:|---:|---:|:-:|---|",
    ]
    for protocolo, grupo in df.groupby("protocolo", sort=False):
        a = grupo[grupo.modelo.str.startswith("A_")]
        b = grupo[grupo.modelo.str.startswith("B_")]
        if a.empty or b.empty:
            continue
        ap_a, ap_b = float(a["test_ap"].iloc[0]), float(b["test_ap"].iloc[0])
        d_f1 = float(b["test_f1"].iloc[0] - a["test_f1"].iloc[0])
        ua, ub = float(a["umbral"].iloc[0]), float(b["umbral"].iloc[0])

        # El juicio va en RELATIVO, no en Δ absoluto: el AP vale ~0.11 en el split
        # oficial y ~0.02 en lio_rain, así que un mismo Δ absoluto significa cosas
        # distintas. Con un corte absoluto, el efecto más grande del proyecto (+42.6 %
        # en lio_rain) quedaba rotulado como "sin ganancia".
        rel = (ap_b - ap_a) / ap_a if ap_a > 0 else float("nan")
        if abs(rel) < 0.05:
            lectura = "**B ≈ A**"
        elif rel > 0:
            lectura = "**B > A**"
        else:
            lectura = "**B < A**"

        # Si el Δ F1 relativo excede por mucho al de AP, la ganancia es de calibración.
        f1_a = float(a["test_f1"].iloc[0])
        rel_f1 = d_f1 / f1_a if f1_a > 0 else float("nan")
        if rel_f1 == rel_f1 and rel == rel and rel_f1 > 3 * max(rel, 0.01):
            lectura += " ; el Δ F1 relativo supera por mucho al de AP → **buena parte es calibración**"

        filas.append(
            f"| {ETIQUETAS.get(protocolo, protocolo)} | {ap_a:.4f} → {ap_b:.4f} "
            f"| **{100 * rel:+.1f} %** | {d_f1:+.4f} | {ua:.2f} → {ub:.2f} | {lectura} |"
        )
    return filas


def tabla_baseline(df: pd.DataFrame) -> list[str]:
    """Cada métrica contra el baseline de predecir todos los píxeles como positivos.

    Sin esta referencia, F1 0.18 y F1 0.05 parecen "los dos malos" cuando en realidad
    uno está 3.2x sobre el baseline y el otro por debajo.
    """
    import numpy as np

    sys.path.insert(0, str(RAIZ / "src"))
    from huaicos.dataset.protocols import rows_by_split

    filas = [
        "| Protocolo | % píxeles positivos | Baseline F1 | Modelo F1 | ×base | Baseline AP | Modelo AP | ×base |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for protocolo, grupo in df.groupby("protocolo", sort=False):
        base = protocolo.replace("_con_negativos", "")  # lio_con_negativos -> lio
        cache = RAIZ / "data" / "derived" / ("cache_pn" if "negativos" in protocolo else "cache")
        if not (cache / "index.csv").exists():
            continue
        idx = pd.read_csv(cache / "index.csv")
        masks = np.load(cache / "masks.npy", mmap_mode="r")
        try:
            filas_test = rows_by_split(idx, base)["test"]
        except ValueError:
            continue
        p = float(np.asarray(masks[filas_test]).mean())
        f1_base, ap_base = 2 * p / (p + 1), p
        for fila in grupo.itertuples(index=False):
            modelo = "A sin clima" if "A_" in fila.modelo else "B con clima"
            filas.append(
                f"| {ETIQUETAS.get(protocolo, protocolo)} — {modelo} | {100 * p:.2f}% "
                f"| {f1_base:.4f} | {fila.test_f1:.4f} | **{fila.test_f1 / f1_base:.2f}×** "
                f"| {ap_base:.4f} | {fila.test_ap:.4f} | **{fila.test_ap / ap_base:.2f}×** |"
            )
    return filas


def curvas(df: pd.DataFrame) -> list[str]:
    """Advierte si alguna corrida terminó sin llegar a plateau."""
    lineas = []
    for fila in df.itertuples(index=False):
        nombre = (
            f"run_{fila.protocolo}_{fila.modelo}.json"
            if "negativos" not in fila.protocolo
            else f"run_pn_lio_{fila.modelo}.json"
        )
        ruta = RESULTADOS / nombre
        if not ruta.exists():
            continue
        d = json.loads(ruta.read_text())
        total = len(d["history"])
        if d["best_epoch"] >= total - 2:
            lineas.append(
                f"- `{fila.protocolo}/{fila.modelo}`: mejor época **{d['best_epoch']}** de "
                f"{total} corridas — **no llegó a plateau**, el número es un piso."
            )
    return lineas


def main() -> None:
    df = cargar()
    lineas = [
        "# Resultados de la ablación",
        "",
        "> Generado por `scripts/08_report.py` desde `data/results/*.csv`.",
        "> Métricas **binarias sobre la clase de deslizamiento**, umbral elegido en",
        "> validación maximizando F1. Una sola semilla (42): son resultados **preliminares**.",
        "",
        "## Métricas en test",
        "",
        *tabla_principal(df),
        "",
        "## Contra el baseline trivial (predecir todos los píxeles como positivos)",
        "",
        "Sin esta referencia, un F1 de 0.18 y uno de 0.05 parecen los dos malos; en",
        "realidad uno está 3× sobre el baseline y el otro por debajo.",
        "",
        *tabla_baseline(df),
        "",
        "## Aporte del clima (B − A)",
        "",
        "**AP es la única métrica independiente del umbral.** F1 e IoU dependen del umbral,",
        "que se elige en validación, así que un Δ F1 grande con Δ AP chico significa mejor",
        "calibración y no mejor discriminación.",
        "",
        *tabla_delta(df),
        "",
        "## Contexto: benchmark publicado en la tarjeta del dataset",
        "",
        "| Modelo | Precision | Recall | F1 | IoU | AP |",
        "|---|---:|---:|---:|---:|---:|",
        *[
            f"| {k} | {v[0]:.2f} | {v[1]:.2f} | {v[2]:.2f} | {v[3]:.2f} | {v[4]:.2f} |"
            for k, v in BENCHMARK.items()
        ],
        "",
        "**No es una comparación de igual a igual** y hay que decirlo: esos son modelos",
        "**espacio-temporales** que usan los 15 pasos, entrenados 100 épocas con 3 semillas",
        "y evaluados promediando semillas. Acá hay una U-Net **2D mono-frame**, 60 épocas y",
        "una semilla. El objetivo del proyecto es la ablación controlada A vs B, no batir",
        "el benchmark.",
        "",
    ]

    avisos = curvas(df)
    if avisos:
        lineas += ["## Corridas que no llegaron a plateau", "", *avisos, ""]

    SALIDA.write_text("\n".join(lineas))
    print("\n".join(lineas))
    print(f"\nescrito {SALIDA}")


if __name__ == "__main__":
    main()
