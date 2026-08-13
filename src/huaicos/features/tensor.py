"""Ensamblado del tensor de entrada de la U-Net.

Modelo A: los 14 canales espaciales.
Modelo B: los 14 espaciales + 6 climáticos expandidos como canales constantes.

Los canales espaciales se devuelven **sin normalizar**: la normalización usa
estadísticas calculadas sólo sobre train y se aplica en el `Dataset`. Cachear ya
normalizado obligaría a reconstruir gigabytes para cambiar el esquema.
"""

from pathlib import Path

import numpy as np
import xarray as xr

from huaicos.features.indices import ndmi, ndvi
from huaicos.features.terrain import slope_degrees

__all__ = [
    "CLIMATE_CHANNELS",
    "PIXEL_SIZE_M",
    "SPATIAL_CHANNELS",
    "build_spatial_tensor",
    "expand_climate_channels",
]

BANDAS = ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12")
SPATIAL_CHANNELS = (*BANDAS, "DEM", "slope", "NDVI", "NDMI")

CLIMATE_CHANNELS = (
    "rain24",
    "rain72",
    "rain7d",
    "rain_max_1h",
    "soil_moisture_0_7",
    "soil_moisture_7_28",
)

PIXEL_SIZE_M = 10.0  # paso de la grilla armonizada de Sen12Landslides

# El DEM está en la grilla de 10 m pero el dato es Copernicus WorldDEM-30 replicado por
# vecino más cercano (verificado: ~63-70 % de pares adyacentes idénticos, bloque de ~3 px).
# Declararlo evita el bandeado en el canal de pendiente. Ver `features.terrain`.
DEM_POSTING_M = 30.0


def build_spatial_tensor(
    nc_path: str | Path, *, frame_index: int
) -> tuple[np.ndarray, np.ndarray]:
    """Tensor `(14, 128, 128)` del frame indicado y máscara binaria `(128, 128)`.

    `frame_index` debe ser un frame **pre-evento** (ver `features.frames`). Este módulo
    no lo verifica: la responsabilidad de no mirar el futuro es de quien lo elige.
    """
    with xr.open_dataset(nc_path) as ds:
        n_times = ds.sizes["time"]
        if not 0 <= frame_index < n_times:
            raise ValueError(f"frame_index {frame_index} fuera de rango para {n_times} frames")

        bandas = {
            b: ds[b].isel(time=frame_index).transpose("y", "x").values.astype(np.float32)
            for b in BANDAS
        }
        # DEM y MASK son constantes en el tiempo: se toma el frame 0 siempre.
        dem = ds["DEM"].isel(time=0).transpose("y", "x").values.astype(np.float32)
        mask = (ds["MASK"].isel(time=0).transpose("y", "x").values > 0).astype(np.uint8)

    canales = {
        **bandas,
        "DEM": dem,
        "slope": slope_degrees(
            dem, pixel_size_m=PIXEL_SIZE_M, dem_posting_m=DEM_POSTING_M
        ),
        "NDVI": ndvi(b08=bandas["B08"], b04=bandas["B04"]),
        "NDMI": ndmi(b08=bandas["B08"], b11=bandas["B11"]),
    }
    tensor = np.stack([canales[c] for c in SPATIAL_CHANNELS]).astype(np.float32)
    return tensor, mask


def expand_climate_channels(
    climate: dict[str, float], *, shape: tuple[int, int]
) -> np.ndarray:
    """Expande cada variable climática a un canal constante.

    Es una conveniencia para que el clima entre por la misma U-Net, **no** una
    pretensión de resolución: un patch de 1.28 km cae íntegro dentro de una celda de
    ERA5 de ~25 km. Los NaN se propagan a propósito, para que un patch sin clima sea
    detectable aguas abajo en vez de imputarse en silencio.
    """
    valores = np.array([climate[c] for c in CLIMATE_CHANNELS], dtype=np.float32)
    return np.broadcast_to(valores[:, None, None], (len(CLIMATE_CHANNELS), *shape)).copy()
