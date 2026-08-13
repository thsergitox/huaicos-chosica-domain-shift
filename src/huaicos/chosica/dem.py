"""Degradación de un DEM fino a la grilla de la red.

El DEM local de Chosica tiene 0.5 m de paso; el entrenamiento vio WorldDEM-30 replicado
a 10 m. Bajarlo a 10 m con el remuestreo `average` de GDAL promediaría el nodata -9999
dentro del bloque: un solo píxel inválido en un bloque de 20x20 hunde la celda 27 m, y
en el canal de pendiente eso aparece como un acantilado inventado.
"""

import warnings

import numpy as np

__all__ = ["block_average"]


def block_average(dem: np.ndarray, *, factor: int, nodata: float | None = None) -> np.ndarray:
    """Media por bloques de `factor x factor`, ignorando nodata y NaN.

    Un bloque enteramente sin dato devuelve NaN en vez de un número inventado: aguas
    abajo se ve y se decide, mientras que un cero se confunde con nivel del mar.
    """
    if dem.ndim != 2:
        raise ValueError(f"se espera un DEM 2D (y, x); recibió forma {dem.shape}")
    if factor < 1:
        raise ValueError(f"factor debe ser >= 1; recibió {factor}")

    alto, ancho = dem.shape
    if alto % factor or ancho % factor:
        raise ValueError(
            f"la forma {alto}x{ancho} no es múltiplo de {factor}. Recortar acá "
            "desalinearía el DEM respecto de las bandas: recortá antes, explícitamente."
        )

    z = np.asarray(dem, dtype=np.float64)
    if nodata is not None:
        z = np.where(z == nodata, np.nan, z)

    bloques = z.reshape(alto // factor, factor, ancho // factor, factor)
    with warnings.catch_warnings():
        # Un bloque enteramente sin dato es un resultado esperado, no una anomalía.
        warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
        promedio = np.nanmean(bloques, axis=(1, 3))
    return promedio.astype(np.float32)
