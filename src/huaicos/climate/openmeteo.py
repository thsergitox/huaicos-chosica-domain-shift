"""Cliente del archivo histórico de Open-Meteo (ERA5 / ERA5-Land).

Sustituye a Google Earth Engine, que exige registrar un proyecto de Google Cloud desde
el navegador. Verificado contra la API real (ver `docs/decisiones_verificadas_2026-08-13.md` §5):

- `models=era5` sí devuelve precipitación horaria; `era5_land` la devuelve toda NaN.
- `models=era5_land` sí devuelve humedad de suelo; `era5` no la expone.
- `runoff` no está disponible en ningún modelo, de ahí que `Runoff24` del documento
  técnico se sustituya por `soil_moisture_7_to_28cm`.

Por eso cada `fetch` hace **dos** peticiones: una por modelo.
"""

import time
from dataclasses import dataclass

import httpx
import numpy as np
import pandas as pd

from huaicos.climate.windows import (
    antecedent_rainfall,
    conservative_cutoff,
    hydrological_state,
)

__all__ = [
    "ARCHIVE_URL",
    "CLIMATE_COLUMNS",
    "ClimateQuery",
    "OpenMeteoClient",
    "build_query_plan",
    "grid_key",
]

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

CLIMATE_COLUMNS = (
    "rain24",
    "rain72",
    "rain7d",
    "rain_max_1h",
    "soil_moisture_0_7",
    "soil_moisture_7_28",
)

# Margen extra sobre los 7 días para tolerar huecos al inicio de la serie.
DIAS_CONSULTA = 9


@dataclass(frozen=True)
class ClimateQuery:
    key: tuple[str, str]
    lat: float
    lon: float
    event_date: str


def grid_key(lat: float, lon: float, *, resolution: float) -> str:
    """Identificador de la celda climática que contiene el punto.

    Un patch de 128 px son 1.28 km y las celdas de ERA5 rondan los 25 km: cientos de
    patches comparten celda. Deduplicar por celda baja miles de peticiones a unos pocos
    cientos.
    """
    return f"{round(lat / resolution) * resolution:.4f}_{round(lon / resolution) * resolution:.4f}"


def build_query_plan(
    inventario: pd.DataFrame, *, resolution: float = 0.25
) -> tuple[list[ClimateQuery], dict[str, tuple[str, str]]]:
    """Consultas únicas a hacer, y el mapa `patch_id -> clave de consulta`.

    La consulta usa el **centro de la celda**, no la coordenada de un patch concreto:
    si dependiera de qué patch aparece primero, el resultado cambiaría al reordenar
    las filas.
    """
    con_fecha = inventario[inventario["event_date"].notna()].copy()
    con_fecha["celda_clim"] = [
        grid_key(lat, lon, resolution=resolution)
        for lat, lon in zip(con_fecha["lat"], con_fecha["lon"])
    ]
    con_fecha["fecha_clim"] = con_fecha["event_date"].astype(str)

    asignacion = {
        fila.patch_id: (fila.celda_clim, fila.fecha_clim)
        for fila in con_fecha.itertuples(index=False)
    }

    plan: dict[tuple[str, str], ClimateQuery] = {}
    for celda, fecha in sorted(set(asignacion.values())):
        lat_txt, lon_txt = celda.split("_")
        plan[(celda, fecha)] = ClimateQuery(
            key=(celda, fecha), lat=float(lat_txt), lon=float(lon_txt), event_date=fecha
        )
    return list(plan.values()), asignacion


def _serie(payload: dict, variable: str) -> tuple[np.ndarray, np.ndarray]:
    horas = payload["hourly"]
    t = np.array(horas["time"], dtype="datetime64[h]")
    crudo = horas.get(variable) or []
    v = np.array([np.nan if x is None else x for x in crudo], dtype=np.float64)
    return t, v


class OpenMeteoClient:
    """Consulta una celda-fecha y devuelve las seis features climáticas."""

    def __init__(
        self,
        *,
        max_retries: int = 4,
        backoff_s: float = 1.5,
        timeout_s: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        self.timeout_s = timeout_s
        self._client = client

    def _get(self, params: dict) -> dict | None:
        """Devuelve el JSON, o None si se agotaron los reintentos."""
        cliente = self._client or httpx
        for intento in range(self.max_retries):
            try:
                r = cliente.get(ARCHIVE_URL, params=params, timeout=self.timeout_s)
                if r.status_code == 200:
                    return r.json()
                if r.status_code < 500 and r.status_code != 429:
                    return None  # petición mal formada: reintentar no arregla nada
            except httpx.HTTPError:
                pass
            if self.backoff_s and intento < self.max_retries - 1:
                time.sleep(self.backoff_s * (2**intento))
        return None

    def fetch(self, query: ClimateQuery) -> dict[str, float]:
        cutoff = conservative_cutoff(query.event_date)
        inicio = (cutoff - np.timedelta64(DIAS_CONSULTA, "D")).astype("datetime64[D]")
        fin = (cutoff - np.timedelta64(1, "D")).astype("datetime64[D]")
        comun = {
            "latitude": query.lat,
            "longitude": query.lon,
            "start_date": str(inicio),
            "end_date": str(fin),
            "timezone": "UTC",
        }

        vacio = dict.fromkeys(CLIMATE_COLUMNS, float("nan"))

        lluvia = self._get({**comun, "hourly": "precipitation", "models": "era5"})
        if lluvia is None:
            return vacio
        t_lluvia, precip = _serie(lluvia, "precipitation")
        acumulados = antecedent_rainfall(t_lluvia, precip, cutoff=cutoff)

        suelo = self._get(
            {
                **comun,
                "hourly": "soil_moisture_0_to_7cm,soil_moisture_7_to_28cm",
                "models": "era5_land",
            }
        )
        if suelo is None:
            return vacio
        t_s0, sm0 = _serie(suelo, "soil_moisture_0_to_7cm")
        t_s1, sm1 = _serie(suelo, "soil_moisture_7_to_28cm")

        return {
            "rain24": acumulados.rain24,
            "rain72": acumulados.rain72,
            "rain7d": acumulados.rain7d,
            "rain_max_1h": acumulados.rain_max_1h,
            "soil_moisture_0_7": hydrological_state(t_s0, sm0, cutoff=cutoff),
            "soil_moisture_7_28": hydrological_state(t_s1, sm1, cutoff=cutoff),
        }
