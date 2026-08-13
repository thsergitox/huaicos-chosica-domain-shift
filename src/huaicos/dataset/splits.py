"""Los dos protocolos de partición del proyecto.

- `load_official_split`: reproduce el split de `S12LS-LD` publicado. Comparable con el
  benchmark del paper, pero **reparte al azar dentro de cada inventario**, así que train
  y test comparten región.
- `leave_inventory_out_split`: deja regiones enteras afuera. Es el protocolo del que se
  saca la conclusión sobre el aporte del clima, y el proxy de la transferencia a Chosica.

Ver `docs/decisiones_verificadas_2026-08-13.md` §4 para el porqué de tener los dos.
"""

import json
from pathlib import Path

import pandas as pd

__all__ = ["load_official_split", "pick_holdout_inventories", "leave_inventory_out_split"]

SPLITS = ("train", "val", "test")


def load_official_split(splits_json: str | Path) -> dict[str, str]:
    """`patch_id` (nombre de archivo sin extensión) -> nombre del split.

    Se cruza por el nombre de archivo y no por el campo `id`: el JSON trae
    `id = "italy_1"` mientras el archivo en disco es `italy_s2_1.nc`.
    """
    payload = json.loads(Path(splits_json).read_text())
    return {
        Path(entrada["s2"]).stem: split
        for split in SPLITS
        for entrada in payload.get(split, [])
    }


def pick_holdout_inventories(
    inventario: pd.DataFrame, *, test_frac: float, val_frac: float
) -> tuple[list[str], list[str]]:
    """Elige qué inventarios dejar afuera, empezando por los más chicos.

    Los inventarios son muy desbalanceados (`italy` es el 36 % del dataset). Sacar uno
    grande para test dejaría el train mutilado, así que se acumulan los más chicos hasta
    cubrir la fracción pedida. Determinista: ordena por tamaño y desempata por nombre.
    """
    tamanos = inventario.groupby("inventory").size().sort_values(kind="stable")
    tamanos = tamanos.reset_index(name="n").sort_values(["n", "inventory"], kind="stable")
    total = int(tamanos["n"].sum())

    elegidos: dict[str, list[str]] = {"test": [], "val": []}
    objetivo = {"test": test_frac * total, "val": val_frac * total}
    acumulado = {"test": 0, "val": 0}

    disponibles = list(tamanos.itertuples(index=False))
    for destino in ("test", "val"):
        for fila in list(disponibles):
            if len(disponibles) <= 1:  # siempre queda al menos un inventario para train
                break
            if acumulado[destino] >= objetivo[destino]:
                break
            # No pasarse del objetivo: sumar un inventario grande al final se comería
            # el presupuesto del split siguiente. Se admite el primero aunque exceda,
            # porque un split vacío es peor que uno grande.
            if acumulado[destino] and acumulado[destino] + fila.n > objetivo[destino]:
                break
            elegidos[destino].append(fila.inventory)
            acumulado[destino] += fila.n
            disponibles.remove(fila)

    return elegidos["test"], elegidos["val"]


def leave_inventory_out_split(
    inventario: pd.DataFrame, *, test_inventories: list[str], val_inventories: list[str]
) -> pd.DataFrame:
    """Copia de `inventario` con una columna `split` asignada por región completa."""
    solape = set(test_inventories) & set(val_inventories)
    if solape:
        raise ValueError(f"test y val se solapan en: {sorted(solape)}")

    existentes = set(inventario["inventory"])
    faltantes = (set(test_inventories) | set(val_inventories)) - existentes
    if faltantes:
        raise ValueError(f"inventario no existe en los datos: {sorted(faltantes)}")

    if not existentes - set(test_inventories) - set(val_inventories):
        raise ValueError("no queda ningún inventario para train")

    salida = inventario.copy()
    salida["split"] = "train"
    salida.loc[salida["inventory"].isin(val_inventories), "split"] = "val"
    salida.loc[salida["inventory"].isin(test_inventories), "split"] = "test"
    return salida
