"""Fecha de referencia climática para los patches sin anotación (los negativos).

## Por qué hace falta esta decisión

Los patches no anotados no traen `event_date`, así que no hay ventana de lluvia que
consultar. Pero sin negativos el experimento A vs B no puede responder nada: si el 100 %
de los patches tuvo evento, un canal climático constante por patch no aporta información
para decidir *qué píxel* falló.

## La decisión: control emparejado en espacio y tiempo

Cada negativo hereda la fecha del **positivo anotado más cercano de su misma región**.
El negativo pasa a significar: *"acá también llovió lo mismo, ese mismo día, y no falló
nada"*.

La alternativa —darle a los negativos un día tranquilo cualquiera— haría que el clima
separe las clases de forma trivial (llovió mucho vs. no llovió) y un `B > A` no
demostraría nada sobre susceptibilidad. Con controles emparejados, el clima sólo puede
ayudar si hay una interacción real entre intensidad de lluvia y terreno.

Consecuencia que hay que declarar: **con este diseño el clima queda casi sin poder
discriminante a escala local**, y eso es correcto. A 25 km de resolución, la lluvia no
puede explicar por qué una ladera falló y la de al lado no. Lo que el protocolo
leave-region-out mide entonces es si el clima ayuda a **transferir** el criterio a una
región nueva, que es exactamente la pregunta de Chosica.
"""

import numpy as np
import pandas as pd

__all__ = ["assign_reference_dates"]

RADIO_TIERRA_KM = 6371.0


def _distancias_km(
    lat: np.ndarray, lon: np.ndarray, lat_ref: np.ndarray, lon_ref: np.ndarray
) -> np.ndarray:
    """Matriz de distancias haversine `(n, m)` en kilómetros."""
    lat1, lon1 = np.radians(lat)[:, None], np.radians(lon)[:, None]
    lat2, lon2 = np.radians(lat_ref)[None, :], np.radians(lon_ref)[None, :]
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * RADIO_TIERRA_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def assign_reference_dates(inventario: pd.DataFrame) -> pd.DataFrame:
    """Agrega `reference_date`, `date_source`, `matched_patch_id` y `match_km`.

    - Positivos de un solo evento: su propia fecha (`date_source = "event"`).
    - Negativos: la fecha del positivo más cercano **de su misma región**
      (`date_source = "nearest_positive"`).
    - Sin positivos en su región: sin fecha (`date_source = "sin_control"`). Se descartan
      en vez de inventarles una fecha.
    - Positivos multievento: no sirven como referencia y no reciben fecha propia.
    """
    salida = inventario.copy()
    salida["reference_date"] = None
    salida["date_source"] = "sin_control"
    salida["matched_patch_id"] = None
    salida["match_km"] = np.nan

    es_referencia = (
        salida["annotated"].astype(bool)
        & (salida["n_events"] == 1)
        & salida["event_date"].notna()
    )
    salida.loc[es_referencia, "reference_date"] = salida.loc[es_referencia, "event_date"]
    salida.loc[es_referencia, "date_source"] = "event"

    necesita = ~salida["annotated"].astype(bool)

    # Agrupar por región garantiza que ningún negativo herede la fecha de un evento
    # ocurrido en otro continente.
    for _, grupo in salida.groupby("inventory"):
        refs = grupo[es_referencia.reindex(grupo.index, fill_value=False)]
        objetivos = grupo[necesita.reindex(grupo.index, fill_value=False)]
        if refs.empty or objetivos.empty:
            continue

        d = _distancias_km(
            objetivos["lat"].to_numpy(),
            objetivos["lon"].to_numpy(),
            refs["lat"].to_numpy(),
            refs["lon"].to_numpy(),
        )
        elegido = d.argmin(axis=1)
        salida.loc[objetivos.index, "reference_date"] = refs["event_date"].to_numpy()[elegido]
        salida.loc[objetivos.index, "matched_patch_id"] = refs["patch_id"].to_numpy()[elegido]
        salida.loc[objetivos.index, "match_km"] = d[np.arange(len(elegido)), elegido]
        salida.loc[objetivos.index, "date_source"] = "nearest_positive"

    return salida
