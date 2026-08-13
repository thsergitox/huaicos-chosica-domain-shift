"""Agregación de condiciones antecedentes sobre series horarias.

Este módulo es el único lugar donde se decide qué horas entran en las features
climáticas. Toda la prevención de fuga temporal del proyecto vive acá: las ventanas
son semiabiertas `[cutoff - Δ, cutoff)`, así que ninguna observación en el instante
del corte o posterior puede influir en una feature.
"""

from dataclasses import dataclass

import numpy as np

__all__ = ["AntecedentRainfall", "antecedent_rainfall", "conservative_cutoff", "hydrological_state"]

HORAS_24 = np.timedelta64(24, "h")
HORAS_72 = np.timedelta64(72, "h")
HORAS_7D = np.timedelta64(168, "h")


@dataclass(frozen=True)
class AntecedentRainfall:
    """Lluvia acumulada e intensidad pico antes del corte, en mm y mm/h."""

    rain24: float
    rain72: float
    rain7d: float
    rain_max_1h: float


def conservative_cutoff(event_date) -> np.datetime64:
    """Instante a partir del cual no se mira nada, dado un `event_date` diario.

    `event_date` en Sen12Landslides tiene resolución de día, sin hora. Cortar a la
    medianoche del día del evento descarta el día entero: si el huaico ocurrió a las
    03:00, esa lluvia queda fuera. Es deliberadamente pesimista — el error va en la
    dirección de subestimar la señal, nunca de filtrar el futuro.
    """
    if event_date is None or (isinstance(event_date, str) and not event_date.strip()):
        raise ValueError(
            "event_date vacío. Los patches no anotados no traen fecha de evento y "
            "necesitan una fecha de referencia explícita."
        )
    return np.datetime64(event_date, "D").astype("datetime64[h]")


def _antes_del_corte(
    times: np.ndarray, values: np.ndarray, cutoff: np.datetime64
) -> tuple[np.ndarray, np.ndarray]:
    if len(times) != len(values):
        raise ValueError(f"times y values deben tener igual longitud: {len(times)} vs {len(values)}")
    t = np.asarray(times, dtype="datetime64[h]")
    v = np.asarray(values, dtype=np.float64)
    orden = np.argsort(t, kind="stable")
    t, v = t[orden], v[orden]
    anteriores = t < cutoff
    return t[anteriores], v[anteriores]


def _acumular(t: np.ndarray, v: np.ndarray, cutoff: np.datetime64, delta: np.timedelta64) -> float:
    """Suma de la ventana; NaN si la ventana no tiene ni una observación válida."""
    en_ventana = t >= cutoff - delta
    trozo = v[en_ventana]
    if trozo.size == 0 or np.all(np.isnan(trozo)):
        return float("nan")
    return float(np.nansum(trozo))


def antecedent_rainfall(
    times: np.ndarray, precip_mm: np.ndarray, *, cutoff: np.datetime64
) -> AntecedentRainfall:
    """Rain24 / Rain72 / Rain7d / RainMax1h a partir de una serie horaria de lluvia.

    `RainMax1h` sustituye al `RainMax30` del documento técnico: la cadencia de 30
    minutos requiere IMERG vía Earth Engine (ver `docs/decisiones_verificadas_2026-08-13.md`).
    """
    t, v = _antes_del_corte(times, precip_mm, cutoff)
    en_7d = t >= cutoff - HORAS_7D
    pico_trozo = v[en_7d]
    pico = (
        float("nan")
        if pico_trozo.size == 0 or np.all(np.isnan(pico_trozo))
        else float(np.nanmax(pico_trozo))
    )
    return AntecedentRainfall(
        rain24=_acumular(t, v, cutoff, HORAS_24),
        rain72=_acumular(t, v, cutoff, HORAS_72),
        rain7d=_acumular(t, v, cutoff, HORAS_7D),
        rain_max_1h=pico,
    )


def hydrological_state(
    times: np.ndarray, values: np.ndarray, *, cutoff: np.datetime64
) -> float:
    """Última observación válida estrictamente anterior al corte.

    Para humedad de suelo interesa el estado instantáneo previo al evento, no un
    acumulado: es una variable de almacenamiento, no de flujo.
    """
    t, v = _antes_del_corte(times, values, cutoff)
    validos = v[~np.isnan(v)]
    return float(validos[-1]) if validos.size else float("nan")
