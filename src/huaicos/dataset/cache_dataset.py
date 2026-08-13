"""Dataset de PyTorch sobre la caché de tensores precomputados.

La caché guarda las bandas **crudas**; la normalización vive acá porque sus estadísticas
se calculan sólo con las filas de train (§15 del documento técnico).

`use_climate` es el único interruptor entre el Modelo A (14 canales) y el B (20). Los
primeros 14 canales son bit a bit idénticos en ambos: si el preprocesamiento difiriera,
la ablación mediría eso y no el aporte del clima.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from huaicos.features.tensor import CLIMATE_CHANNELS, SPATIAL_CHANNELS

__all__ = ["NORM_PHYSICAL", "HuaicoDataset", "NormStats", "random_flip_rot90"]

# Canales que conservan su escala física: ya están acotados en [-1, 1] y el z-score
# sólo destruiría su interpretabilidad.
NORM_PHYSICAL = ("NDVI", "NDMI")

STD_MINIMO = 1e-3


@dataclass(frozen=True)
class NormStats:
    spatial_mean: np.ndarray
    spatial_std: np.ndarray
    climate_mean: np.ndarray
    climate_std: np.ndarray

    @classmethod
    def from_train(
        cls,
        spatial: np.ndarray,
        climate: np.ndarray,
        *,
        rows: np.ndarray,
        chunk: int = 512,
    ) -> "NormStats":
        """Media y desvío por canal usando **sólo** las filas de train.

        Se acumula por bloques en vez de indexar el memmap de una sola vez: con los
        negativos incluidos, el train son ~8,300 patches y `spatial[rows]` en float32
        pediría ~7.6 GB de RAM de golpe.
        """
        n_canales = len(SPATIAL_CHANNELS)
        suma = np.zeros(n_canales, dtype=np.float64)
        suma_cuadrados = np.zeros(n_canales, dtype=np.float64)
        n_valores = 0

        for inicio in range(0, len(rows), chunk):
            bloque = np.asarray(spatial[rows[inicio : inicio + chunk]], dtype=np.float64)
            suma += bloque.sum(axis=(0, 2, 3))
            suma_cuadrados += (bloque**2).sum(axis=(0, 2, 3))
            n_valores += bloque.shape[0] * bloque.shape[2] * bloque.shape[3]

        media = (suma / n_valores).astype(np.float32)
        varianza = np.maximum(suma_cuadrados / n_valores - (suma / n_valores) ** 2, 0.0)
        desvio = np.maximum(np.sqrt(varianza).astype(np.float32), STD_MINIMO)

        for nombre in NORM_PHYSICAL:
            i = SPATIAL_CHANNELS.index(nombre)
            media[i], desvio[i] = 0.0, 1.0

        clima = np.asarray(climate[rows], dtype=np.float32)
        return cls(
            spatial_mean=media,
            spatial_std=desvio,
            climate_mean=clima.mean(axis=0),
            climate_std=np.maximum(clima.std(axis=0), STD_MINIMO),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(
                {
                    "spatial_channels": list(SPATIAL_CHANNELS),
                    "climate_channels": list(CLIMATE_CHANNELS),
                    "spatial_mean": self.spatial_mean.tolist(),
                    "spatial_std": self.spatial_std.tolist(),
                    "climate_mean": self.climate_mean.tolist(),
                    "climate_std": self.climate_std.tolist(),
                },
                indent=2,
            )
        )

    @classmethod
    def load(cls, path: str | Path) -> "NormStats":
        d = json.loads(Path(path).read_text())
        return cls(
            spatial_mean=np.array(d["spatial_mean"], dtype=np.float32),
            spatial_std=np.array(d["spatial_std"], dtype=np.float32),
            climate_mean=np.array(d["climate_mean"], dtype=np.float32),
            climate_std=np.array(d["climate_std"], dtype=np.float32),
        )


def random_flip_rot90(
    x: np.ndarray, y: np.ndarray, *, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Flips y rotaciones de 90° aplicados a imagen y máscara **con la misma decisión**.

    Desincronizar imagen y máscara es el bug clásico de augmentation en segmentación:
    entrena con etiquetas desplazadas y la loss baja igual, así que no se nota.

    No se alteran colores: las bandas espectrales tienen significado físico (§16).
    """
    if rng.random() < 0.5:
        x, y = x[:, ::-1, :], y[::-1, :]
    if rng.random() < 0.5:
        x, y = x[:, :, ::-1], y[:, ::-1]
    giros = int(rng.integers(0, 4))
    if giros:
        x, y = np.rot90(x, giros, axes=(1, 2)), np.rot90(y, giros, axes=(0, 1))
    return np.ascontiguousarray(x), np.ascontiguousarray(y)


class HuaicoDataset(Dataset):
    def __init__(
        self,
        spatial: np.ndarray,
        masks: np.ndarray,
        climate: np.ndarray,
        *,
        rows: np.ndarray,
        norm: NormStats,
        use_climate: bool,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.spatial = spatial
        self.masks = masks
        self.climate = climate
        self.rows = np.asarray(rows)
        self.norm = norm
        self.use_climate = use_climate
        self.augment = augment
        self.seed = seed

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        fila = int(self.rows[i])

        x = np.asarray(self.spatial[fila], dtype=np.float32)
        x = (x - self.norm.spatial_mean[:, None, None]) / self.norm.spatial_std[:, None, None]
        y = np.asarray(self.masks[fila], dtype=np.float32)

        if self.use_climate:
            clima = np.asarray(self.climate[fila], dtype=np.float32)
            clima = (clima - self.norm.climate_mean) / self.norm.climate_std
            canales = np.broadcast_to(clima[:, None, None], (len(clima), *y.shape))
            x = np.concatenate([x, canales], axis=0)

        if self.augment:
            # Semilla derivada de (seed, índice) para que el aumento sea distinto por
            # muestra pero reproducible entre corridas.
            x, y = random_flip_rot90(x, y, rng=np.random.default_rng((self.seed, fila)))

        return torch.from_numpy(x), torch.from_numpy(y).unsqueeze(0)
