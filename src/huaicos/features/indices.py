"""Índices espectrales de diferencia normalizada derivados de Sentinel-2."""

import numpy as np

__all__ = ["normalized_difference", "ndvi", "ndmi"]


def normalized_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(a - b) / (a + b), con 0 donde el denominador se anula.

    Los patches traen 255 como nodata en SCL y ceros en bandas sin dato; ahí el
    denominador es 0. Devolver NaN propagaría el veneno hasta la loss, así que se
    fuerza 0 en esos píxeles.
    """
    a32 = np.asarray(a, dtype=np.float32)
    b32 = np.asarray(b, dtype=np.float32)
    denom = a32 + b32
    return np.divide(
        a32 - b32,
        denom,
        out=np.zeros_like(denom, dtype=np.float32),
        where=denom != 0,
    )


def ndvi(*, b08: np.ndarray, b04: np.ndarray) -> np.ndarray:
    """Índice de vegetación: (NIR - Rojo) / (NIR + Rojo)."""
    return normalized_difference(b08, b04)


def ndmi(*, b08: np.ndarray, b11: np.ndarray) -> np.ndarray:
    """Índice de humedad: (NIR - SWIR1) / (NIR + SWIR1)."""
    return normalized_difference(b08, b11)
