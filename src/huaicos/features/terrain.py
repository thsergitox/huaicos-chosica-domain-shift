"""Derivadas topográficas del DEM.

## El DEM de Sen12Landslides no es de 10 m

Está armonizado a la grilla de 10 m de Sentinel-2, pero **el dato es Copernicus
WorldDEM-30 replicado por vecino más cercano**. Verificado sobre 34 patches con relieve:
el 63 % de los pares adyacentes en `x` y el 70 % en `y` tienen valor **idéntico**, o sea
un bloque efectivo de ~3 px.

Calcular el gradiente directo con paso de 10 m sobre esa escalera da cero dentro de cada
bloque y concentra todo el desnivel en el borde, dividido por 10 m en vez de 30: infla el
borde y aplana el interior. Sobre una rampa analítica de 20° replicada 3×, el gradiente
directo produce valores entre 0° y 29° con 230 veces más energía de alta frecuencia que
el terreno real.

`dem_posting_m` declara el espaciado verdadero del dato. Promediar sobre el bloque antes
de derivar recupera la pendiente real (sesgo +0.01° en la rampa de prueba) y elimina el
bandeado.
"""

import numpy as np
from scipy.ndimage import uniform_filter

__all__ = ["slope_degrees"]


def slope_degrees(
    dem: np.ndarray, *, pixel_size_m: float, dem_posting_m: float | None = None
) -> np.ndarray:
    """Pendiente en grados a partir de un DEM 2D.

    `pixel_size_m` es el paso de la grilla y es obligatorio: la pendiente sólo es
    adimensional después de dividir el desnivel por la distancia real, y asumir 1 m por
    píxel aplana todo el terreno por un factor de 10 en Sen12Landslides.

    `dem_posting_m` es el espaciado **verdadero** del dato de elevación. Si es mayor que
    el paso de grilla, el DEM fue remuestreado y se promedia sobre el bloque antes de
    derivar. Por defecto se asume que coinciden y no se suaviza nada.
    """
    if dem.ndim != 2:
        raise ValueError(
            f"slope_degrees espera un DEM 2D (y, x); recibió forma {dem.shape}. "
            "El DEM del .nc viene como (time, y, x) y es constante en el tiempo: "
            "seleccioná un paso temporal antes de llamar."
        )

    z = np.asarray(dem, dtype=np.float64)

    if dem_posting_m is not None:
        if dem_posting_m < pixel_size_m:
            raise ValueError(
                f"dem_posting_m ({dem_posting_m}) menor que pixel_size_m ({pixel_size_m}): "
                "un DEM más fino que la grilla no puede haber sido replicado."
            )
        bloque = int(round(dem_posting_m / pixel_size_m))
        if bloque > 1:
            z = uniform_filter(z, size=bloque, mode="nearest")

    dz_dy, dz_dx = np.gradient(z, pixel_size_m)
    return np.degrees(np.arctan(np.hypot(dz_dx, dz_dy))).astype(np.float32)
