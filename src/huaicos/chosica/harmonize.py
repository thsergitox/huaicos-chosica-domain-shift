"""Armonización radiométrica de Sentinel-2 L2A traído de fuera de Sen12Landslides.

A partir de la baseline de procesamiento **04.00** (2022-01-25) ESA suma un offset de
1000 DN a la reflectancia de fondo de atmósfera. Sen12Landslides está construido sobre
la convención anterior, así que un producto nuevo hay que devolverlo a esa escala antes
de que toque la red.

Lo que **no** se puede hacer es decidirlo por la fecha. Medido sobre el mismo desierto
de 2x2 km al oeste de Chosica, con las escenas que sirve Earth Search de Element84:

    baseline 03.01 (2021-10-27 / 10-22)   B04 mediana 2522 / 2430 DN
    baseline 05.11 (2025-12-15/20/27)     B04 mediana 2448 / 2432 / 2448 DN

No hay brecha de 1000 DN entre baselines, o sea que **ese proveedor ya restó el
offset** y lo declara en `earthsearch:boa_offset_applied`. Restarlo de nuevo por fecha
correría el dominio 1000 DN en la dirección contraria a la que se quiere corregir.
La regla, entonces, es: manda el metadato del ítem; la baseline sólo decide si el
metadato falta.
"""

__all__ = [
    "BASELINE_CON_OFFSET",
    "BOA_OFFSET_DN",
    "REFLECTANCE_MAX",
    "harmonize_reflectance",
    "offset_pending",
]

import numpy as np

BOA_OFFSET_DN = 1000
REFLECTANCE_MAX = 10000

# Primera baseline de procesamiento que introduce el offset (2022-01-25).
BASELINE_CON_OFFSET = (4, 0)


def _parse_baseline(baseline: str | None) -> tuple[int, int]:
    if baseline is None:
        raise ValueError(
            "no hay ni `offset_applied` ni baseline de procesamiento: sin uno de los dos "
            "no se puede saber si el producto lleva el offset BOA, y adivinar corre el "
            "dominio 1000 DN sin dejar rastro."
        )
    partes = str(baseline).split(".")
    try:
        mayor, menor = int(partes[0]), int(partes[1])
    except (IndexError, ValueError) as exc:
        raise ValueError(f"baseline de procesamiento ilegible: {baseline!r}") from exc
    return mayor, menor


def offset_pending(*, offset_applied: bool | None, processing_baseline: str | None) -> bool:
    """¿Queda por restar el offset BOA a este producto?

    Son dos condiciones distintas y hay que evaluar las dos: que el producto **tenga**
    offset (lo dice la baseline) y que el proveedor no lo haya restado ya (lo dice
    `offset_applied`). Confundirlas es el error caro: un ítem de baseline 03.01 llega
    con `offset_applied=False` porque no había nada que aplicar, y tratarlo como
    "pendiente" le resta 1000 DN a un producto que nunca los tuvo.
    """
    if offset_applied:
        return False
    return _parse_baseline(processing_baseline) >= BASELINE_CON_OFFSET


def harmonize_reflectance(bands: np.ndarray, *, subtract_offset: bool) -> np.ndarray:
    """Lleva DN de L2A a la convención de Sen12Landslides: offset restado y [0, 10000].

    El acotado no es cosmético: restar 1000 a un píxel oscuro da negativo, y en los
    `.nc` de Sen12Landslides el mínimo observado es 0.
    """
    salida = np.asarray(bands, dtype=np.float32)
    if subtract_offset:
        salida = salida - BOA_OFFSET_DN
    return np.clip(salida, 0.0, float(REFLECTANCE_MAX)).astype(np.float32)
