#!/usr/bin/env python
"""Reconstruye la tabla completa de resultados desde los `run_*.json`.

`04_train_ablation.py` reescribe `ablation_summary.csv` en cada invocación, así que una
corrida de un solo protocolo borra las filas de los demás. Ya pasó: una corrida de
`lio_rain` dejó el resumen con dos filas. Los `run_*.json` son la fuente de verdad —
uno por corrida, con la curva de entrenamiento completa— y de ahí se reconstruye todo.

Agrega la columna que hace interpretables las métricas: la razón contra el **baseline
trivial** (predecir todos los píxeles como positivos). Un F1 de 0.18 y uno de 0.05 parecen
igual de malos y son 3.10x y 0.48x la misma vara.

Uso:
  python scripts/15_consolidar_resultados.py
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from huaicos.training.metrics import trivial_f1

RAIZ = Path(__file__).resolve().parents[1]
RESULTADOS = RAIZ / "data" / "results"

# Qué significa cada corrida, para que la tabla se lea sin tener que abrir el código.
ENTRADA = {
    "cache_post": ("post-evento", "detección: la cicatriz está en la entrada"),
    "": ("pre-evento", "predicción: la cicatriz todavía no ocurrió"),
}
PROTOCOLO = {
    "official": "split publicado; train y test comparten región",
    "lio": "leave-inventory-out; 4 regiones nunca vistas",
    "lio_rain": "leave-inventory-out sólo disparadores de lluvia",
    "pn_lio": "leave-inventory-out con negativos (patches sin evento)",
}


def _partir(nombre: str) -> tuple[str, str, str]:
    """`official_B_con_clima_cache_post` -> (protocolo, modelo, sufijo de caché)."""
    sufijo = "cache_post" if nombre.endswith("_cache_post") else ""
    base = nombre[: -len("_cache_post")] if sufijo else nombre
    for p in sorted(PROTOCOLO, key=len, reverse=True):
        if base.startswith(p + "_"):
            return p, base[len(p) + 1 :], sufijo
    return "desconocido", base, sufijo


def main() -> None:
    filas = []
    for ruta in sorted(RESULTADOS.glob("run_*.json")):
        d = json.loads(ruta.read_text())
        protocolo, modelo, sufijo = _partir(ruta.stem[len("run_") :])
        m = d["test_metrics"]
        base = trivial_f1(m["positive_rate"])
        entrada, glosa = ENTRADA[sufijo]
        filas.append(
            {
                "protocolo": protocolo,
                "modelo": modelo,
                "entrada": entrada,
                "canales": d["config"]["in_channels"],
                "epoca": d["best_epoch"],
                "umbral": round(d["threshold"], 3),
                "test_iou": round(m["iou"], 4),
                "test_f1": round(m["f1"], 4),
                "test_precision": round(m["precision"], 4),
                "test_recall": round(m["recall"], 4),
                "test_ap": round(m["ap"], 4),
                "pct_positivos": round(m["positive_rate"] * 100, 2),
                "f1_trivial": round(base, 4),
                "razon_f1": round(m["f1"] / base, 2) if base else float("nan"),
                "razon_ap": round(m["ap"] / m["positive_rate"], 2),
                "glosa": glosa,
                "segundos": round(d["seconds"]),
            }
        )

    df = pd.DataFrame(filas).sort_values(["entrada", "protocolo", "modelo"])
    columnas = [
        "protocolo", "modelo", "entrada", "canales", "epoca", "umbral",
        "test_iou", "test_f1", "test_ap", "pct_positivos", "f1_trivial",
        "razon_f1", "razon_ap",
    ]
    print(df[columnas].to_string(index=False))
    print("\nglosa de protocolos:")
    for p in df["protocolo"].unique():
        print(f"  {p:10s} {PROTOCOLO.get(p, '?')}")

    salida = RESULTADOS / "resultados_todos.csv"
    df.to_csv(salida, index=False)
    print(f"\n{len(df)} corridas -> {salida}")


if __name__ == "__main__":
    main()
