"""Selección del frame pre-evento usando la máscara de escena SCL.

El documento técnico daba por hecho que se podía usar `time[pre]` directamente. En los
archivos reales hay frames completamente nublados: en `chimanimani_s2_1000` la media de
B04 salta de ~400 a 2620 en un paso temporal. Tomar el frame a ciegas mete una nube como
entrada del modelo.
"""

import numpy as np

__all__ = [
    "NODATA_SCL",
    "UNUSABLE_SCL",
    "select_post_event_frame",
    "select_pre_event_frame",
    "unusable_fraction",
]

NODATA_SCL = 255

# Clasificación de escena de Sentinel-2 L2A. Se descartan nodata, saturado, sombra de
# nube, nube media/alta y cirros. La clase 2 (sombra topográfica) se CONSERVA: es masiva
# en terreno montañoso, que es exactamente donde ocurren los deslizamientos.
UNUSABLE_SCL = frozenset({0, 1, 3, 8, 9, 10, NODATA_SCL})


def unusable_fraction(scl_frame: np.ndarray) -> float:
    """Proporción de píxeles inservibles en un frame."""
    return float(np.isin(scl_frame, list(UNUSABLE_SCL)).mean())


def select_pre_event_frame(
    scl: np.ndarray, *, pre_index: int | None
) -> tuple[int | None, float | None]:
    """Índice del frame pre-evento más limpio, y su fracción inservible.

    Sólo se consideran los frames `0..pre_index`. Ante empate gana el más cercano al
    evento, que describe mejor el estado del terreno justo antes de la falla.

    No descarta patches por su cuenta: devuelve la fracción para que quien llama decida
    el umbral. Filtrar acá esconderia cuántos patches se pierden.
    """
    if pre_index is None:
        return None, None
    if scl.ndim != 3:
        raise ValueError(f"se espera un cubo SCL 3D (time, y, x); recibió {scl.shape}")
    if not 0 <= pre_index < scl.shape[0]:
        raise ValueError(f"pre_index {pre_index} fuera de rango para {scl.shape[0]} frames")

    fracciones = [unusable_fraction(scl[t]) for t in range(pre_index + 1)]
    mejor = min(range(len(fracciones)), key=lambda t: (fracciones[t], -t))
    return mejor, fracciones[mejor]


def select_post_event_frame(
    scl: np.ndarray, *, post_index: int | None
) -> tuple[int | None, float | None]:
    """Índice del frame post-evento más limpio, y su fracción inservible.

    Espejo de `select_pre_event_frame`, pero mirando `post_index..T-1`. Ante empate gana
    el **más temprano**: la cicatriz recién ocurrida es la menos revegetada y la que mejor
    coincide con la máscara anotada.

    Existe para el experimento de control: con este frame en la entrada la cicatriz es
    visible y la tarea pasa a ser **detección**, que es la del benchmark publicado. La
    diferencia entre entrenar con uno y con otro mide cuánto del rendimiento viene de la
    tarea y cuánto de la implementación.
    """
    if post_index is None:
        return None, None
    if scl.ndim != 3:
        raise ValueError(f"se espera un cubo SCL 3D (time, y, x); recibió {scl.shape}")
    if not 0 <= post_index < scl.shape[0]:
        raise ValueError(
            f"post_index {post_index} fuera de rango para {scl.shape[0]} frames"
        )

    fracciones = {t: unusable_fraction(scl[t]) for t in range(post_index, scl.shape[0])}
    mejor = min(fracciones, key=lambda t: (fracciones[t], t))
    return mejor, fracciones[mejor]
