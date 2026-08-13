import httpx
import numpy as np
import pandas as pd
import pytest
import respx

from huaicos.climate.openmeteo import (
    ARCHIVE_URL,
    CLIMATE_COLUMNS,
    ClimateQuery,
    OpenMeteoClient,
    build_query_plan,
    grid_key,
)

LAT, LON = -19.98, 32.81


def respuesta_lluvia(n_horas: int = 24 * 9, mm_por_hora: float = 2.0) -> dict:
    t = np.datetime64("2019-03-06T00", "h") + np.arange(n_horas, dtype="timedelta64[h]")
    return {
        "latitude": LAT,
        "longitude": LON,
        "hourly_units": {"precipitation": "mm"},
        "hourly": {
            "time": [str(x) for x in t],
            "precipitation": [mm_por_hora] * n_horas,
        },
    }


def respuesta_suelo(n_horas: int = 24 * 9) -> dict:
    t = np.datetime64("2019-03-06T00", "h") + np.arange(n_horas, dtype="timedelta64[h]")
    return {
        "latitude": LAT,
        "longitude": LON,
        "hourly_units": {"soil_moisture_0_to_7cm": "m³/m³"},
        "hourly": {
            "time": [str(x) for x in t],
            "soil_moisture_0_to_7cm": [0.42] * n_horas,
            "soil_moisture_7_to_28cm": [0.31] * n_horas,
        },
    }


class TestGridKey:
    def test_agrupa_coordenadas_dentro_de_la_misma_celda(self):
        """Un patch mide 1.28 km; la celda de ERA5 son ~25 km. Dos patches vecinos
        caen en la misma celda y no hace falta consultar dos veces."""
        assert grid_key(-19.98, 32.81, resolution=0.25) == grid_key(
            -19.99, 32.82, resolution=0.25
        )

    def test_separa_coordenadas_de_celdas_distintas(self):
        assert grid_key(-19.98, 32.81, resolution=0.25) != grid_key(
            -19.60, 32.81, resolution=0.25
        )

    def test_es_estable_y_hashable(self):
        k = grid_key(-19.98, 32.81, resolution=0.25)
        assert k == grid_key(-19.98, 32.81, resolution=0.25)
        assert hash(k) is not None


class TestBuildQueryPlan:
    def test_deduplica_por_celda_y_fecha(self):
        inv = pd.DataFrame(
            {
                "patch_id": ["a", "b", "c"],
                "lat": [-19.98, -19.99, -19.98],
                "lon": [32.81, 32.82, 32.81],
                "event_date": ["2019-03-15", "2019-03-15", "2019-04-20"],
            }
        )
        plan, asignacion = build_query_plan(inv, resolution=0.25)
        assert len(plan) == 2  # (celda, 03-15) y (celda, 04-20)
        assert asignacion["a"] == asignacion["b"]
        assert asignacion["a"] != asignacion["c"]

    def test_descarta_patches_sin_fecha(self):
        inv = pd.DataFrame(
            {
                "patch_id": ["a", "b"],
                "lat": [-19.98, -19.98],
                "lon": [32.81, 32.81],
                "event_date": ["2019-03-15", None],
            }
        )
        plan, asignacion = build_query_plan(inv, resolution=0.25)
        assert len(plan) == 1
        assert "b" not in asignacion

    def test_el_plan_es_deterministico(self):
        inv = pd.DataFrame(
            {
                "patch_id": [f"p{i}" for i in range(20)],
                "lat": np.linspace(-20, -19, 20),
                "lon": np.linspace(32, 33, 20),
                "event_date": ["2019-03-15"] * 20,
            }
        )
        a, _ = build_query_plan(inv, resolution=0.25)
        b, _ = build_query_plan(inv, resolution=0.25)
        assert [q.key for q in a] == [q.key for q in b]

    def test_la_consulta_usa_el_centro_de_la_celda_no_un_patch_arbitrario(self):
        """Si se usara la coordenada del primer patch, el resultado dependería del
        orden de las filas y dejaría de ser reproducible."""
        inv = pd.DataFrame(
            {
                "patch_id": ["a", "b"],
                "lat": [-19.94, -20.06],
                "lon": [32.81, 32.81],
                "event_date": ["2019-03-15", "2019-03-15"],
            }
        )
        plan, _ = build_query_plan(inv, resolution=0.25)
        assert len(plan) == 1
        assert plan[0].lat == pytest.approx(-20.0)


class TestOpenMeteoClient:
    @respx.mock
    def test_calcula_las_seis_variables(self):
        respx.get(ARCHIVE_URL).mock(
            side_effect=[
                httpx.Response(200, json=respuesta_lluvia()),
                httpx.Response(200, json=respuesta_suelo()),
            ]
        )
        q = ClimateQuery(key=("c", "2019-03-15"), lat=LAT, lon=LON, event_date="2019-03-15")
        got = OpenMeteoClient().fetch(q)
        assert set(got) == set(CLIMATE_COLUMNS)
        assert got["rain24"] == pytest.approx(48.0)  # 2 mm/h * 24
        assert got["rain72"] == pytest.approx(144.0)
        assert got["rain7d"] == pytest.approx(336.0)
        assert got["rain_max_1h"] == pytest.approx(2.0)
        assert got["soil_moisture_0_7"] == pytest.approx(0.42)
        assert got["soil_moisture_7_28"] == pytest.approx(0.31)

    @respx.mock
    def test_pide_una_ventana_que_cubre_los_siete_dias_previos(self):
        ruta = respx.get(ARCHIVE_URL).mock(
            side_effect=[
                httpx.Response(200, json=respuesta_lluvia()),
                httpx.Response(200, json=respuesta_suelo()),
            ]
        )
        q = ClimateQuery(key=("c", "2019-03-15"), lat=LAT, lon=LON, event_date="2019-03-15")
        OpenMeteoClient().fetch(q)
        params = dict(ruta.calls[0].request.url.params)
        assert params["start_date"] <= "2019-03-08"
        assert params["end_date"] < "2019-03-15"  # nunca el día del evento

    @respx.mock
    def test_usa_era5_para_lluvia_y_era5_land_para_suelo(self):
        """Verificado contra la API real: era5_land devuelve precipitación toda NaN,
        y era5 no expone humedad de suelo. Hay que pedir cada variable a su modelo."""
        ruta = respx.get(ARCHIVE_URL).mock(
            side_effect=[
                httpx.Response(200, json=respuesta_lluvia()),
                httpx.Response(200, json=respuesta_suelo()),
            ]
        )
        q = ClimateQuery(key=("c", "2019-03-15"), lat=LAT, lon=LON, event_date="2019-03-15")
        OpenMeteoClient().fetch(q)
        p_lluvia = dict(ruta.calls[0].request.url.params)
        p_suelo = dict(ruta.calls[1].request.url.params)
        assert p_lluvia["models"] == "era5"
        assert "precipitation" in p_lluvia["hourly"]
        assert p_suelo["models"] == "era5_land"
        assert "soil_moisture_0_to_7cm" in p_suelo["hourly"]

    @respx.mock
    def test_reintenta_ante_error_transitorio(self):
        respx.get(ARCHIVE_URL).mock(
            side_effect=[
                httpx.Response(429, json={"reason": "rate limit"}),
                httpx.Response(200, json=respuesta_lluvia()),
                httpx.Response(200, json=respuesta_suelo()),
            ]
        )
        q = ClimateQuery(key=("c", "2019-03-15"), lat=LAT, lon=LON, event_date="2019-03-15")
        got = OpenMeteoClient(max_retries=3, backoff_s=0.0).fetch(q)
        assert got["rain24"] == pytest.approx(48.0)

    @respx.mock
    def test_devuelve_nan_tras_agotar_los_reintentos_en_vez_de_explotar(self):
        """Un patch sin clima se descarta después; tirar la corrida entera por una
        celda fallida sería peor."""
        respx.get(ARCHIVE_URL).mock(return_value=httpx.Response(500))
        q = ClimateQuery(key=("c", "2019-03-15"), lat=LAT, lon=LON, event_date="2019-03-15")
        got = OpenMeteoClient(max_retries=2, backoff_s=0.0).fetch(q)
        assert all(np.isnan(got[c]) for c in CLIMATE_COLUMNS)

    @respx.mock
    def test_los_nulos_de_la_api_no_rompen_el_calculo(self):
        payload = respuesta_lluvia()
        payload["hourly"]["precipitation"][:10] = [None] * 10
        respx.get(ARCHIVE_URL).mock(
            side_effect=[
                httpx.Response(200, json=payload),
                httpx.Response(200, json=respuesta_suelo()),
            ]
        )
        q = ClimateQuery(key=("c", "2019-03-15"), lat=LAT, lon=LON, event_date="2019-03-15")
        got = OpenMeteoClient().fetch(q)
        assert not np.isnan(got["rain24"])
