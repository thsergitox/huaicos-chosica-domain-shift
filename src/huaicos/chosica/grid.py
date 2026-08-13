"""Corte de un AOI continuo en los patches de 128x128 que espera la U-Net.

Sen12Landslides entrega recortes independientes; un AOI es un lienzo continuo. Cuando
el lado no es múltiplo del patch hay tres salidas: descartar el resto, rellenar con
ceros, o pegar el último patch al borde. Se elige la tercera: descartar pierde terreno
y rellenar mete un borde artificial que el modelo nunca vio.
"""

import numpy as np

__all__ = ["cut_patches", "tile_origins"]


def _origenes_1d(largo: int, patch: int, stride: int) -> list[int]:
    ultimo = largo - patch
    origenes = list(range(0, ultimo + 1, stride))
    if origenes[-1] != ultimo:
        origenes.append(ultimo)
    return origenes


def tile_origins(
    *, height_px: int, width_px: int, patch_px: int = 128, stride_px: int | None = None
) -> list[tuple[int, int]]:
    """Esquinas superiores izquierdas que cubren el lienzo entero, en orden de lectura."""
    stride = patch_px if stride_px is None else stride_px
    if stride <= 0:
        raise ValueError(f"stride debe ser positivo; recibió {stride}")
    if height_px < patch_px or width_px < patch_px:
        raise ValueError(
            f"lienzo {height_px}x{width_px} más chico que el patch de {patch_px} px"
        )
    return [
        (f, c)
        for f in _origenes_1d(height_px, patch_px, stride)
        for c in _origenes_1d(width_px, patch_px, stride)
    ]


def cut_patches(
    field: np.ndarray, origins: list[tuple[int, int]], *, patch_px: int = 128
) -> np.ndarray:
    """Apila los recortes `(N, C, patch, patch)` de un lienzo `(C, H, W)`."""
    if field.ndim != 3:
        raise ValueError(f"se espera un lienzo (C, H, W); recibió forma {field.shape}")
    _, alto, ancho = field.shape
    for f, c in origins:
        if f < 0 or c < 0 or f + patch_px > alto or c + patch_px > ancho:
            raise ValueError(
                f"origen ({f}, {c}) fuera del lienzo {alto}x{ancho} para patch {patch_px}"
            )
    return np.stack([field[:, f : f + patch_px, c : c + patch_px] for f, c in origins])
