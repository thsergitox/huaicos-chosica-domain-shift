"""Definición de los protocolos de evaluación. Única fuente de verdad.

El experimento se corre bajo dos protocolos porque el split oficial, por sí solo, no
puede responder la pregunta de investigación (ver
`docs/decisiones_verificadas_2026-08-13.md` §4).
"""

import numpy as np
import pandas as pd

__all__ = ["CLOUD_MAX", "LIO_TEST", "LIO_VAL", "rows_by_split"]

# Fracción máxima de píxeles inservibles (nube, sombra de nube, nodata) tolerada en el
# frame pre-evento elegido.
CLOUD_MAX = 0.30

# Regiones dejadas fuera del entrenamiento, elegidas por **diversidad de régimen
# climático**, no por tamaño: un greedy por tamaño dejaba sólo 3 regiones en train con
# `italy` copando el 76 %, que es peor para medir generalización.
#
# test: monzón de la India, templado de Japón, árido/deshielo de Asia Central, y China.
#       Cuatro regímenes en tres continentes, ninguno visto en entrenamiento.
# val:  tifones de Filipinas, oceánico templado de Nueva Zelanda, tropical de Indonesia.
LIO_TEST = ("thrissur", "hokkaido", "kyrgyzstan2", "china")
LIO_VAL = ("itogon", "newzealand", "indonesia")

# --- Disparador del evento, leído de inventories.shp (columna `event_type`) -----------
#
# Un deslizamiento disparado por SISMO no tiene relación causal con la lluvia antecedente,
# así que mezclarlo con eventos por lluvia mete un confundidor de primer orden en la
# ablación A vs B.
#
# El split `lio` de arriba se eligió por diversidad climática ANTES de descubrir estas
# etiquetas, y quedó contaminado: val 63.2 % sísmico, test 28.5 %, train sólo 1.2 %.
# Se conserva para poder reportar la comparación, pero la conclusión sale de `lio_rain`.
#
# `ann_id` de los .nc NO indexa inventories.shp (es un id local por inventario), así que
# el disparador sólo se puede asignar a nivel de **inventario**, no de patch.
TRIGGER_POR_INVENTARIO = {
    "chimanimani": "Rainfall",
    "hiroshima": "Rainfall",
    "italy": "Rainfall",
    "thrissur": "Rainfall",
    "dominicamaria": "Hurricane",
    "itogon": "Cyclone",
    "lanaodelnorte": "Tropical Storm",
    "hokkaido": "Earthquake",
    "indonesia": "Earthquake",
    "nepal": "Earthquake",
    "newzealand": "Earthquake",
    "usa_puertorico": "Earthquake",
    "china": "desconocido",
    "kyrgyzstan1": "desconocido",
    "kyrgyzstan2": "desconocido",
    "usa_alaska": "desconocido",
}

DISPARADORES_LLUVIA = frozenset({"Rainfall", "Hurricane", "Cyclone", "Tropical Storm"})

INVENTARIOS_LLUVIA = frozenset(
    inv for inv, d in TRIGGER_POR_INVENTARIO.items() if d in DISPARADORES_LLUVIA
)

# Split sobre inventarios exclusivamente disparados por lluvia, que es el mecanismo de
# los huaicos de Chosica. Sin sismos en ninguno de los tres conjuntos.
LIO_RAIN_TEST = ("thrissur", "itogon")  # monzón de la India + tifón de Filipinas
LIO_RAIN_VAL = ("dominicamaria",)  # huracán en el Caribe


def rows_by_split(index: pd.DataFrame, protocolo: str) -> dict[str, np.ndarray]:
    """Índices de fila de la caché por split, para el protocolo pedido."""
    utilizables = index[index["cloud_frac"] <= CLOUD_MAX]

    if protocolo == "official":
        elegibles = utilizables[utilizables["official_split"].notna()]
        return {
            nombre: elegibles.index[elegibles["official_split"] == nombre].to_numpy()
            for nombre in ("train", "val", "test")
        }
    if protocolo == "lio_rain":
        # Sólo inventarios disparados por lluvia: descarta los sísmicos y los de
        # disparador desconocido antes de partir.
        utilizables = utilizables[utilizables["inventory"].isin(INVENTARIOS_LLUVIA)]
        test, val = LIO_RAIN_TEST, LIO_RAIN_VAL
    elif protocolo == "lio":
        test, val = LIO_TEST, LIO_VAL
    else:
        raise ValueError(f"protocolo desconocido: {protocolo!r}")

    # Se recalcula sobre la cohorte real: el `lio_split` de inventory.csv se armó antes
    # de filtrar por evento único, disponibilidad de clima y nubosidad.
    inventario = utilizables["inventory"]
    return {
        "test": utilizables.index[inventario.isin(test)].to_numpy(),
        "val": utilizables.index[inventario.isin(val)].to_numpy(),
        "train": utilizables.index[~inventario.isin(set(test) | set(val))].to_numpy(),
    }
