"""Cuantificación del corrimiento de dominio canal por canal.

La pregunta: normalizando con las estadísticas de `train`, ¿en cuántos desvíos estándar
de `train` queda corrida la media de cada canal en la región nueva? Un canal con
`shift_sigma = 3` entra a la red como una entrada que en entrenamiento aparecía en el
0.3 % más extremo.

Es deliberado que las estadísticas de referencia entren como argumento y no se
recalculen: recalcular sobre la región nueva deja todos los `shift_sigma` en 0 por
construcción y esconde justamente lo que se quiere medir.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = ["ChannelShift", "channel_shifts", "outlier_fraction", "shifts_dataframe"]


@dataclass(frozen=True)
class ChannelShift:
    channel: str
    train_mean: float
    train_std: float
    target_mean: float
    target_std: float

    def __post_init__(self) -> None:
        if not self.train_std > 0:
            raise ValueError(
                f"train_std de {self.channel!r} es {self.train_std}: un canal degenerado "
                "en train hace explotar el z-score sin avisar."
            )

    @property
    def shift_sigma(self) -> float:
        """Diferencia de medias medida en desvíos estándar de train."""
        return (self.target_mean - self.train_mean) / self.train_std

    @property
    def std_ratio(self) -> float:
        """Dispersión del destino relativa a la de train. 1.0 = mismo contraste."""
        return self.target_std / self.train_std


def channel_shifts(
    stack: np.ndarray,
    *,
    channels: tuple[str, ...],
    train_mean,
    train_std,
    axis: int = 1,
) -> list[ChannelShift]:
    """Un `ChannelShift` por canal de `stack`, reduciendo todos los demás ejes.

    Sirve tanto para el tensor espacial `(N, C, H, W)` como para el climático `(N, C)`.
    Los NaN se ignoran: los patches con nube o sin DEM los traen y contarlos como cero
    falsearía la media hacia abajo.
    """
    arr = np.asarray(stack, dtype=np.float64)
    media_train = np.atleast_1d(np.asarray(train_mean, dtype=np.float64))
    desvio_train = np.atleast_1d(np.asarray(train_std, dtype=np.float64))

    if arr.shape[axis] != len(channels):
        raise ValueError(
            f"el stack tiene {arr.shape[axis]} canales en el eje {axis} y se nombraron "
            f"{len(channels)}"
        )
    if len(media_train) != len(channels) or len(desvio_train) != len(channels):
        raise ValueError(
            f"se nombraron {len(channels)} canales pero las estadísticas de train traen "
            f"{len(media_train)} medias y {len(desvio_train)} desvíos"
        )

    otros = tuple(e for e in range(arr.ndim) if e != axis)
    with np.errstate(invalid="ignore"):
        media = np.nanmean(arr, axis=otros)
        desvio = np.nanstd(arr, axis=otros)

    return [
        ChannelShift(
            channel=nombre,
            train_mean=float(media_train[i]),
            train_std=float(desvio_train[i]),
            target_mean=float(media[i]),
            target_std=float(desvio[i]),
        )
        for i, nombre in enumerate(channels)
    ]


def outlier_fraction(
    stack: np.ndarray, *, train_mean, train_std, k: float = 3.0, axis: int = 1
) -> np.ndarray:
    """Fracción de valores que caen fuera de `mean ± k*std` de train, por canal.

    Complementa a `shift_sigma`: dos canales pueden tener la misma media corrida y muy
    distinta proporción de píxeles en un régimen que la red nunca vio. Bajo la hipótesis
    de dominios iguales y distribución normal, con `k = 3` esto debería dar 0.0027.
    """
    arr = np.asarray(stack, dtype=np.float64)
    media = np.atleast_1d(np.asarray(train_mean, dtype=np.float64))
    desvio = np.atleast_1d(np.asarray(train_std, dtype=np.float64))
    if arr.shape[axis] != len(media) or len(media) != len(desvio):
        raise ValueError(
            f"el stack tiene {arr.shape[axis]} canales en el eje {axis} y las "
            f"estadísticas de train traen {len(media)} medias y {len(desvio)} desvíos"
        )

    forma = [1] * arr.ndim
    forma[axis] = len(media)
    z = (arr - media.reshape(forma)) / desvio.reshape(forma)

    otros = tuple(e for e in range(arr.ndim) if e != axis)
    fuera = np.abs(z) > k
    validos = ~np.isnan(z)
    return (fuera & validos).sum(axis=otros) / np.maximum(validos.sum(axis=otros), 1)


def shifts_dataframe(shifts: list[ChannelShift], *, sort: bool = True) -> pd.DataFrame:
    """Tabla del diagnóstico, por defecto ordenada por magnitud del corrimiento."""
    df = pd.DataFrame(
        [
            {
                "channel": s.channel,
                "train_mean": s.train_mean,
                "train_std": s.train_std,
                "target_mean": s.target_mean,
                "target_std": s.target_std,
                "shift_sigma": s.shift_sigma,
                "std_ratio": s.std_ratio,
            }
            for s in shifts
        ]
    )
    if sort:
        df = df.reindex(df["shift_sigma"].abs().sort_values(ascending=False).index)
    return df.reset_index(drop=True)
