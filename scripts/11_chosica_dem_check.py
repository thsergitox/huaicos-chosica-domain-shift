#!/usr/bin/env python
"""¿Qué DEM usar en Chosica: el local de 0.5 m o Copernicus GLO-30?

La tentación es usar el dato mejor: hay un MDT de dron de 0.5 m. Pero el modelo no vio
pendientes de 0.5 m ni de 10 m, vio pendientes de WorldDEM-30 replicado. La pregunta no
es cuál DEM es más exacto, es cuál produce un canal de pendiente **dentro del dominio de
entrenamiento**, y eso se mide.

Se comparan tres reconstrucciones del mismo terreno (la huella del MDT local, ~4.5x2.6 km)
sobre la MISMA grilla de 10 m:

  A  Copernicus GLO-30 -> 10 m por vecino más cercano, slope(pixel=10, posting=30)
  B  MDT local 0.5 m -> 10 m por media de bloque,      slope(pixel=10, posting=10)
  C  MDT local 0.5 m -> 30 m -> replicado a 10 m,      slope(pixel=10, posting=30)

A es lo que hace el pipeline; B es la tentación; C aísla cuánto del cambio viene del
posting y cuánto de la fuente del dato.

Uso:
  python scripts/11_chosica_dem_check.py
"""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("AWS_NO_SIGN_REQUEST", "YES")
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds
from scipy.ndimage import binary_erosion, distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from huaicos.chosica.dem import block_average
from huaicos.dataset.protocols import rows_by_split
from huaicos.features.tensor import PIXEL_SIZE_M, SPATIAL_CHANNELS
from huaicos.features.terrain import slope_degrees

RAIZ = Path(__file__).resolve().parents[1]
CHOSICA = RAIZ / "data" / "derived" / "chosica"
CACHE = RAIZ / "data" / "derived" / "cache"
RESULTADOS = RAIZ / "data" / "results"
MDT_LOCAL = RAIZ / "notebooks" / "RO-MDT-R2.tif"

FACTOR_LOCAL = int(PIXEL_SIZE_M / 0.5)  # 0.5 m -> 10 m
POSTING_GRUESO = 30.0


def _rellenar(dem: np.ndarray) -> np.ndarray:
    """Rellena los huecos con el valor válido más cercano.

    Rellenar con la mediana crearía acantilados de cientos de metros en el borde del
    vuelo. Sólo se comparan celdas del interior, pero un relleno plano contaminaría el
    estencil de las que sí se comparan.
    """
    hueco = ~np.isfinite(dem)
    if not hueco.any():
        return dem
    _, indices = distance_transform_edt(hueco, return_distances=True, return_indices=True)
    return dem[tuple(indices)]


def stats_slope_train() -> tuple[float, float]:
    """Media y desvío del canal de pendiente en el train de leave-inventory-out."""
    spatial = np.load(CACHE / "spatial.npy", mmap_mode="r")
    index = pd.read_csv(CACHE / "index.csv")
    filas = rows_by_split(index, "lio")["train"]
    i = SPATIAL_CHANNELS.index("slope")
    suma = suma2 = 0.0
    total = 0
    for inicio in range(0, len(filas), 256):
        bloque = np.asarray(spatial[filas[inicio : inicio + 256], i], dtype=np.float64)
        suma += bloque.sum()
        suma2 += (bloque**2).sum()
        total += bloque.size
    media = suma / total
    return media, float(np.sqrt(max(suma2 / total - media**2, 0.0)))


def descripcion(
    nombre: str, pendiente: np.ndarray, mascara: np.ndarray, media_train: float, desvio_train: float
) -> dict:
    plano = pendiente[mascara & np.isfinite(pendiente)]
    return {
        "reconstruccion": nombre,
        "media": float(plano.mean()),
        "p50": float(np.percentile(plano, 50)),
        "p99": float(np.percentile(plano, 99)),
        "max": float(plano.max()),
        "frac_sobre_45": float((plano > 45).mean()),
        "shift_sigma": (float(plano.mean()) - media_train) / desvio_train,
    }


def main() -> None:
    meta = json.loads((CHOSICA / "aoi_meta.json").read_text())
    transform = rasterio.Affine(*meta["transform"])
    dem_cop_aoi = np.load(CHOSICA / "aoi_spatial.npy")[SPATIAL_CHANNELS.index("DEM")]

    with rasterio.open(MDT_LOCAL) as ds:
        b = ds.bounds
        nodata = ds.nodata
        # Huella del MDT local recortada a celdas enteras de la grilla de 10 m del AOI.
        col0 = int(np.ceil((b.left - transform.c) / PIXEL_SIZE_M))
        col1 = int(np.floor((b.right - transform.c) / PIXEL_SIZE_M))
        fila0 = int(np.ceil((transform.f - b.top) / PIXEL_SIZE_M))
        fila1 = int(np.floor((transform.f - b.bottom) / PIXEL_SIZE_M))
        oeste = transform.c + col0 * PIXEL_SIZE_M
        norte = transform.f - fila0 * PIXEL_SIZE_M
        este = transform.c + col1 * PIXEL_SIZE_M
        sur = transform.f - fila1 * PIXEL_SIZE_M
        w = from_bounds(oeste, sur, este, norte, ds.transform)
        w = w.round_offsets().round_lengths()
        fino = ds.read(1, window=w).astype(np.float64)

    alto10, ancho10 = fila1 - fila0, col1 - col0
    print(f"huella común: {ancho10 * PIXEL_SIZE_M / 1000:.2f} x {alto10 * PIXEL_SIZE_M / 1000:.2f} km "
          f"= {alto10}x{ancho10} celdas de 10 m")
    fino = fino[: alto10 * FACTOR_LOCAL, : ancho10 * FACTOR_LOCAL]
    print(f"MDT local leído: {fino.shape} px de 0.5 m | nodata {nodata} "
          f"({np.mean(fino == nodata) * 100:.2f} %)")

    media_train, desvio_train = stats_slope_train()
    print(f"pendiente en train (lio): media {media_train:.2f}° desvío {desvio_train:.2f}°")

    # Sólo se comparan las celdas de 10 m ENTERAMENTE cubiertas por el vuelo, erosionadas
    # por el radio del estencil: con 69.71 % de nodata, promediar bloques a medio cubrir
    # inventa mesetas y el p50 de la pendiente sale 0°.
    cobertura = block_average((fino != nodata).astype(np.float64), factor=FACTOR_LOCAL)
    completa = cobertura >= 1.0
    interior = binary_erosion(completa, np.ones((7, 7), dtype=bool))
    print(f"celdas de 10 m con cobertura total: {completa.mean() * 100:.1f} % "
          f"| interior comparable: {interior.mean() * 100:.1f} % ({int(interior.sum())} celdas)")

    # A — lo que usa el pipeline
    dem_a = dem_cop_aoi[fila0:fila1, col0:col1].astype(np.float64)
    slope_a = slope_degrees(dem_a, pixel_size_m=PIXEL_SIZE_M, dem_posting_m=POSTING_GRUESO)

    # B — la tentación: el dato más fino, a su posting real
    dem_b = block_average(fino, factor=FACTOR_LOCAL, nodata=nodata)
    slope_b = slope_degrees(_rellenar(dem_b), pixel_size_m=PIXEL_SIZE_M, dem_posting_m=None)

    # C — el mismo dato local, degradado al posting de entrenamiento
    factor_30 = int(POSTING_GRUESO / 0.5)
    recorte = fino[: (fino.shape[0] // factor_30) * factor_30, : (fino.shape[1] // factor_30) * factor_30]
    grueso = _rellenar(block_average(recorte, factor=factor_30, nodata=nodata))
    dem_c = np.repeat(np.repeat(grueso, 3, axis=0), 3, axis=1)
    slope_c = slope_degrees(dem_c, pixel_size_m=PIXEL_SIZE_M, dem_posting_m=POSTING_GRUESO)
    interior_c = interior[: dem_c.shape[0], : dem_c.shape[1]]

    filas = [
        descripcion("A  CopDEM-30 -> 10 m vecino (pipeline)", slope_a, interior, media_train, desvio_train),
        descripcion("B  MDT 0.5 m -> 10 m, posting real 10 m", slope_b, interior, media_train, desvio_train),
        descripcion("C  MDT 0.5 m -> 30 m -> 10 m replicado", slope_c, interior_c, media_train, desvio_train),
    ]
    tabla = pd.DataFrame(filas)
    print("\n" + "=" * 96)
    print("PENDIENTE SOBRE LA MISMA HUELLA, TRES RECONSTRUCCIONES")
    print("=" * 96)
    print(tabla.to_string(index=False, float_format=lambda v: f"{v:8.3f}"))

    # Diferencia de elevación entre fuentes: separa el error del DEM del efecto del posting.
    dif = dem_a[interior] - dem_b[interior]
    print(f"\nelevación CopDEM-30 menos MDT local: media {dif.mean():+.2f} m | "
          f"desvío {dif.std():.2f} m | p1 {np.percentile(dif, 1):+.1f} p99 {np.percentile(dif, 99):+.1f}")
    print(f"correlación entre las dos pendientes: "
          f"{np.corrcoef(slope_a[interior].ravel(), slope_b[interior].ravel())[0, 1]:.3f}")

    tabla.to_csv(RESULTADOS / "chosica_dem_comparacion.csv", index=False)
    print(f"\nescrito en {RESULTADOS / 'chosica_dem_comparacion.csv'}")


if __name__ == "__main__":
    main()
