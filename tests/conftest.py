"""Fixtures que replican la estructura verificada de los .nc de Sen12Landslides.

Los atributos, dtypes y dimensiones acá son los que se observaron abriendo
`chimanimani_s2_1002.nc` (anotado) y `chimanimani_s2_1000.nc` (no anotado).
Sintetizarlos mantiene los tests rápidos y herméticos; la validación contra los
archivos reales vive en los tests marcados `red`.
"""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

BANDAS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]

FECHAS_ANOTADO = [
    "2018-09-06", "2018-10-01", "2018-10-26", "2018-11-20", "2018-12-20",
    "2019-01-19", "2019-02-23", "2019-02-28", "2019-03-10", "2019-03-20",
    "2019-03-25", "2019-05-04", "2019-05-19", "2019-06-08", "2019-08-27",
]

DATA_REAL = Path(__file__).resolve().parents[1] / "data" / "sen12ls" / "patches_s2"


def _construir_patch(
    ruta: Path,
    *,
    fechas: list[str],
    positivos: int,
    attrs: dict,
    semilla: int = 0,
) -> Path:
    rng = np.random.default_rng(semilla)
    t, h, w = len(fechas), 128, 128
    variables = {
        b: (("time", "x", "y"), rng.integers(0, 10000, (t, h, w), dtype=np.int16))
        for b in BANDAS
    }
    variables["SCL"] = (("time", "x", "y"), np.full((t, h, w), 4, dtype=np.int16))

    # MASK: polígono estático replicado en los 15 pasos (estructura real verificada)
    plano = np.zeros((h, w), dtype=np.uint8)
    plano.ravel()[:positivos] = 1
    variables["MASK"] = (("time", "x", "y"), np.broadcast_to(plano, (t, h, w)).copy())

    # DEM: constante en el tiempo (verificado: np.all(dem == dem[0]) es True)
    dem = rng.integers(1000, 1600, (h, w)).astype(np.int16)
    variables["DEM"] = (("time", "x", "y"), np.broadcast_to(dem, (t, h, w)).copy())

    ds = xr.Dataset(
        variables,
        coords={
            "x": 480000.0 + np.arange(w) * 10.0,
            "y": 7791360.0 - np.arange(h) * 10.0,
            "time": np.array([np.datetime64(f) for f in fechas]),
        },
        attrs=attrs,
    )
    ds.to_netcdf(ruta)
    ds.close()
    return ruta


@pytest.fixture
def patch_anotado(tmp_path: Path) -> Path:
    return _construir_patch(
        tmp_path / "chimanimani_s2_1002.nc",
        fechas=FECHAS_ANOTADO,
        positivos=89,
        attrs={
            "ann_id": "10,12,74",
            "ann_bbox": "(480344.99, 7790165.0, 480385.0, 7790225.0)",
            "event_date": "2019-03-15",
            "date_confidence": 1.0,
            "pre_post_dates": "{'pre': 8, 'post': 9}",
            "annotated": "True",
            "satellite": "s2",
            "center_lat": 7790720.0,
            "center_lon": 480640.0,
            "crs": "EPSG:32736",
        },
    )


@pytest.fixture
def patch_no_anotado(tmp_path: Path) -> Path:
    """Los no anotados traen los atributos de evento como strings vacíos."""
    return _construir_patch(
        tmp_path / "chimanimani_s2_1000.nc",
        fechas=FECHAS_ANOTADO,
        positivos=0,
        semilla=1,
        attrs={
            "ann_id": "",
            "ann_bbox": "",
            "event_date": "",
            "date_confidence": "",
            "pre_post_dates": "",
            "annotated": "False",
            "satellite": "s2",
            "center_lat": 7788160.0,
            "center_lon": 480640.0,
            "crs": "EPSG:32736",
        },
    )


@pytest.fixture
def patch_multievento(tmp_path: Path) -> Path:
    """Copiado de `newzealand_s2_2724` real: 6 eventos entre 2016 y 2022, con
    `pre_post_dates` como lista de dicts y más confianzas que fechas."""
    return _construir_patch(
        tmp_path / "newzealand_s2_2724.nc",
        fechas=FECHAS_ANOTADO,
        positivos=310,
        semilla=2,
        attrs={
            "ann_id": "823,822,852,855,789,790",
            "ann_bbox": "(0,0,1,1)",
            "event_date": "2016-10-03,2022-01-15,2021-09-17,2017-06-10,2022-01-20,2022-01-30",
            "date_confidence": (
                "0.693835381826657,0.690529727637496,0.427044198377604,"
                "0.481206517229993,0.4307048222931,0.417616141715896"
            ),
            "pre_post_dates": (
                "{'pre': 0, 'post': 1},{'pre': 9, 'post': 10},{'pre': 7, 'post': 8},"
                "{'pre': 2, 'post': 3},{'pre': 10, 'post': 11},{'pre': 13, 'post': 14}"
            ),
            "annotated": "True",
            "satellite": "s2",
            "center_lat": 7790720.0,
            "center_lon": 480640.0,
            "crs": "EPSG:32736",
        },
    )


@pytest.fixture
def patches_dir() -> Path:
    """Directorio con los 13,628 .nc reales extraídos."""
    if not DATA_REAL.is_dir():
        pytest.skip(f"datos reales ausentes en {DATA_REAL}")
    return DATA_REAL
