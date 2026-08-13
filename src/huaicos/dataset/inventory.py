"""Construcción del inventario tabular de patches y validación de sus metadatos."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from huaicos.dataset.patch_meta import pre_event_index, read_patch_meta

__all__ = ["build_inventory", "verify_pre_post_semantics"]


def _fila(path: Path) -> dict:
    meta = asdict(read_patch_meta(path))
    meta["path"] = str(meta["path"])
    meta["times"] = ",".join(meta["times"])
    meta["event_dates"] = ",".join(meta["event_dates"])
    return meta


def build_inventory(
    patches_dir: str | Path,
    *,
    official_splits: dict[str, str] | None = None,
    workers: int = 8,
) -> pd.DataFrame:
    """Una fila por `.nc`, ordenada por `patch_id` para que el resultado sea reproducible."""
    patches_dir = Path(patches_dir)
    archivos = sorted(patches_dir.glob("*.nc"))
    if not archivos:
        raise FileNotFoundError(f"no hay archivos .nc en {patches_dir}")

    if workers > 1 and len(archivos) > 32:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            filas = list(pool.map(_fila, archivos, chunksize=32))
    else:
        filas = [_fila(a) for a in archivos]

    df = pd.DataFrame(filas).sort_values("patch_id", kind="stable").reset_index(drop=True)
    df["official_split"] = df["patch_id"].map(official_splits or {})
    return df


def verify_pre_post_semantics(inventario: pd.DataFrame) -> dict:
    """Contrasta el `pre` declarado contra el índice recalculado desde las fechas.

    Es la validación empírica de que `pre_post_dates` son índices y no conteos. Una tasa
    alta confirma la interpretación; las discrepancias hay que mirarlas una por una antes
    de construir tensores, porque cada una es un candidato a fuga temporal.

    Sólo entran los patches de **un** evento: con varios, ni `event_date` ni
    `pre_post_dates` representan al patch como un todo.
    """
    anotados = inventario[
        inventario["annotated"]
        & inventario["event_date"].notna()
        & (inventario["n_events"] == 1)
    ]
    discrepancias: list[tuple[str, int, int]] = []
    coinciden = 0

    for fila in anotados.itertuples(index=False):
        times = pd.to_datetime(list(fila.times.split(","))).values
        correcto = pre_event_index(times, event_date=fila.event_date, declared_pre=None)
        declarado = None if pd.isna(fila.declared_pre) else int(fila.declared_pre)
        if declarado is not None and declarado == correcto:
            coinciden += 1
        else:
            discrepancias.append((fila.patch_id, declarado, correcto))

    n = len(anotados)
    return {
        "n_anotados": n,
        "coinciden": coinciden,
        "tasa": (coinciden / n) if n else 0.0,
        "discrepancias": discrepancias,
    }
