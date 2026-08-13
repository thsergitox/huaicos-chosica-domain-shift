"""Lectura de metadata de un patch NetCDF de Sen12Landslides.

Tres trampas de los archivos reales que este módulo resuelve, documentadas en
`docs/decisiones_verificadas_2026-08-13.md`:

1. `center_lat` / `center_lon` son coordenadas **UTM proyectadas**, no lat/lon.
2. `pre_post_dates` contiene **índices** del eje temporal, no conteos de frames.
3. `MASK` y `DEM` son **estáticos**: los 15 pasos temporales son idénticos.
4. `event_date`, `date_confidence`, `ann_id` y `pre_post_dates` pueden ser **listas**
   separadas por coma: el 19 % de los patches anotados agrupa varios eventos, a veces
   separados por años. Sus longitudes no están alineadas entre sí.
"""

import ast
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import xarray as xr
from pyproj import Transformer

__all__ = ["PatchMeta", "pre_event_index", "read_patch_meta"]


@dataclass(frozen=True)
class PatchMeta:
    patch_id: str
    path: Path
    inventory: str
    annotated: bool
    event_dates: tuple[str, ...]
    n_events: int
    event_date: str | None
    """Fecha primaria. Sólo se define cuando el patch tiene **exactamente un** evento;
    con varios, ninguna ventana de lluvia explica la máscara y forzar una elección
    metería ruido de etiqueta silencioso."""
    date_confidence_min: float | None
    declared_pre: int | None
    declared_post: int | None
    pre_index: int | None
    n_times: int
    times: tuple[str, ...]
    lon: float
    lat: float
    crs: str
    positive_pixels: int
    mask_is_static: bool


def pre_event_index(
    times: np.ndarray, *, event_date: str | None, declared_pre: int | None
) -> int | None:
    """Índice del último frame estrictamente anterior al día del evento.

    Se recalcula siempre desde las fechas y sólo se acepta `declared_pre` si coincide.
    Confiar en el metadato sin verificar sería aceptar fuga temporal a ciegas: un
    índice corrido en uno mete la imagen post-evento —con la cicatriz ya visible—
    como entrada del modelo.

    Un frame del mismo día del evento **no** cuenta como previo: la hora del huaico
    no se conoce.
    """
    if event_date is None:
        return None
    corte = np.datetime64(event_date, "D")
    previos = np.flatnonzero(np.asarray(times, dtype="datetime64[D]") < corte)
    if previos.size == 0:
        return None
    calculado = int(previos[-1])
    return calculado if declared_pre is None else (
        declared_pre if declared_pre == calculado else calculado
    )


AUSENTES = {"", "none", "nan", "null", "na"}


def _texto(valor) -> str | None:
    if valor is None:
        return None
    texto = str(valor).strip()
    return None if texto.lower() in AUSENTES else texto


def _lista(valor) -> list[str]:
    """Divide por coma descartando centinelas de ausencia.

    Los archivos reales traen `event_date` vacío, con la cadena literal `"None"`, o con
    una lista de fechas. Sin este filtro, `"None"` se cuenta como un evento y luego
    revienta al parsear la fecha.
    """
    texto = _texto(valor)
    if texto is None:
        return []
    return [t.strip() for t in texto.split(",") if t.strip().lower() not in AUSENTES]


def _confianza_minima(valor) -> float | None:
    """Mínimo de la lista de confianzas.

    Sólo se resume el mínimo porque las listas de `event_date` y `date_confidence` no
    están alineadas posicionalmente: hay patches con 6 fechas y 8 confianzas.
    """
    valores = []
    for t in _lista(valor):
        try:
            valores.append(float(t))
        except ValueError:
            continue
    return min(valores) if valores else None


def _pre_post(valor) -> tuple[int | None, int | None]:
    """`pre`/`post` del **único** evento, o (None, None) si hay varios o ninguno.

    El atributo puede ser un dict o una lista de dicts separados por coma, uno por
    evento. Con varios eventos no hay un par (pre, post) que represente al patch.
    """
    texto = _texto(valor)
    if texto is None:
        return None, None
    try:
        parseado = ast.literal_eval(texto)
    except (ValueError, SyntaxError):
        return None, None
    if isinstance(parseado, tuple):  # "{...},{...}" se evalúa como tupla de dicts
        return (None, None) if len(parseado) != 1 else _extraer_pre_post(parseado[0])
    return _extraer_pre_post(parseado)


def _extraer_pre_post(d) -> tuple[int | None, int | None]:
    if not isinstance(d, dict):
        return None, None
    pre, post = d.get("pre"), d.get("post")
    return (
        int(pre) if pre is not None else None,
        int(post) if post is not None else None,
    )


def read_patch_meta(path: str | Path) -> PatchMeta:
    """Extrae la metadata de un `.nc` sin cargar los cubos de bandas."""
    path = Path(path)
    with xr.open_dataset(path) as ds:
        attrs = ds.attrs
        crs = str(attrs.get("crs", ""))

        # center_lat/center_lon son northing/easting en el CRS del patch, no lat/lon.
        easting = float(attrs["center_lon"])
        northing = float(attrs["center_lat"])
        lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(
            easting, northing
        )

        times = np.asarray(ds["time"].values, dtype="datetime64[D]")
        mask = ds["MASK"].values
        mask_estatica = bool(np.array_equal(mask, np.broadcast_to(mask[0], mask.shape)))
        positivos = int((mask[0] > 0).sum())

        event_dates = _lista(attrs.get("event_date"))
        event_date = event_dates[0] if len(event_dates) == 1 else None
        confianza_min = _confianza_minima(attrs.get("date_confidence"))
        declared_pre, declared_post = _pre_post(attrs.get("pre_post_dates"))

    partes = path.stem.split("_")
    inventory = "_".join(partes[:-2]) if len(partes) >= 3 else path.stem

    return PatchMeta(
        patch_id=path.stem,
        path=path,
        inventory=inventory,
        annotated=str(attrs.get("annotated", "")).strip().lower() == "true",
        event_dates=tuple(event_dates),
        n_events=len(event_dates),
        event_date=event_date,
        date_confidence_min=confianza_min,
        declared_pre=declared_pre,
        declared_post=declared_post,
        pre_index=pre_event_index(times, event_date=event_date, declared_pre=declared_pre),
        n_times=len(times),
        times=tuple(np.datetime_as_string(times, unit="D")),
        lon=float(lon),
        lat=float(lat),
        crs=crs,
        positive_pixels=positivos,
        mask_is_static=mask_estatica,
    )
