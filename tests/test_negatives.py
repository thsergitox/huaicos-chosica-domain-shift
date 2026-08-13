import numpy as np
import pandas as pd
import pytest

from huaicos.dataset.negatives import assign_reference_dates


def inventario(filas: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(filas)


class TestAssignReferenceDates:
    @pytest.fixture
    def datos(self):
        return inventario(
            [
                # positivos: dos tormentas distintas, lejanas entre sí
                {"patch_id": "a_s2_1", "inventory": "a", "annotated": True, "n_events": 1,
                 "event_date": "2019-03-15", "lat": -20.0, "lon": 32.0},
                {"patch_id": "b_s2_1", "inventory": "b", "annotated": True, "n_events": 1,
                 "event_date": "2018-07-06", "lat": 34.0, "lon": 132.0},
                # negativos: uno junto a cada positivo
                {"patch_id": "a_s2_2", "inventory": "a", "annotated": False, "n_events": 0,
                 "event_date": None, "lat": -20.01, "lon": 32.01},
                {"patch_id": "b_s2_2", "inventory": "b", "annotated": False, "n_events": 0,
                 "event_date": None, "lat": 34.01, "lon": 132.01},
            ]
        )

    def test_cada_negativo_hereda_la_fecha_de_su_positivo_mas_cercano(self, datos):
        """Control emparejado en espacio y tiempo: el negativo representa "acá también
        llovió lo mismo y no falló nada". Aísla el terreno de la lluvia."""
        got = assign_reference_dates(datos).set_index("patch_id")
        assert got.loc["a_s2_2", "reference_date"] == "2019-03-15"
        assert got.loc["b_s2_2", "reference_date"] == "2018-07-06"

    def test_no_toca_la_fecha_de_los_positivos(self, datos):
        got = assign_reference_dates(datos).set_index("patch_id")
        assert got.loc["a_s2_1", "reference_date"] == "2019-03-15"
        assert got.loc["b_s2_1", "reference_date"] == "2018-07-06"

    def test_marca_el_origen_de_la_fecha(self, datos):
        """Hay que poder separar en el análisis las fechas propias de las heredadas."""
        got = assign_reference_dates(datos).set_index("patch_id")
        assert got.loc["a_s2_1", "date_source"] == "event"
        assert got.loc["a_s2_2", "date_source"] == "nearest_positive"

    def test_registra_la_distancia_al_positivo_usado(self, datos):
        got = assign_reference_dates(datos).set_index("patch_id")
        assert got.loc["a_s2_2", "match_km"] < 5.0
        assert np.isnan(got.loc["a_s2_1", "match_km"])

    def test_no_cruza_regiones_cuando_hay_positivo_en_la_propia(self, datos):
        """Un negativo de Zimbabue no puede heredar la fecha de un evento en Japón."""
        got = assign_reference_dates(datos).set_index("patch_id")
        assert got.loc["a_s2_2", "matched_patch_id"] == "a_s2_1"
        assert got.loc["b_s2_2", "matched_patch_id"] == "b_s2_1"

    def test_elige_el_mas_cercano_entre_varios_candidatos(self):
        datos = inventario(
            [
                {"patch_id": "p_lejano", "inventory": "a", "annotated": True, "n_events": 1,
                 "event_date": "2019-01-01", "lat": -21.0, "lon": 32.0},
                {"patch_id": "p_cercano", "inventory": "a", "annotated": True, "n_events": 1,
                 "event_date": "2019-06-01", "lat": -20.001, "lon": 32.0},
                {"patch_id": "n", "inventory": "a", "annotated": False, "n_events": 0,
                 "event_date": None, "lat": -20.0, "lon": 32.0},
            ]
        )
        got = assign_reference_dates(datos).set_index("patch_id")
        assert got.loc["n", "matched_patch_id"] == "p_cercano"
        assert got.loc["n", "reference_date"] == "2019-06-01"

    def test_los_negativos_sin_positivo_en_su_region_quedan_sin_fecha(self):
        """`lanaodelnorte` tiene 71 patches y 0 anotados: no hay control temporal
        posible, así que se descarta en vez de inventarle una fecha."""
        datos = inventario(
            [
                {"patch_id": "a_s2_1", "inventory": "a", "annotated": True, "n_events": 1,
                 "event_date": "2019-03-15", "lat": -20.0, "lon": 32.0},
                {"patch_id": "z_s2_1", "inventory": "huerfana", "annotated": False,
                 "n_events": 0, "event_date": None, "lat": 8.0, "lon": 124.0},
            ]
        )
        got = assign_reference_dates(datos).set_index("patch_id")
        assert got.loc["z_s2_1", "reference_date"] is None
        assert got.loc["z_s2_1", "date_source"] == "sin_control"

    def test_ignora_los_positivos_multievento_como_referencia(self, datos):
        """Un patch multievento no tiene una fecha que lo represente, así que no puede
        servir de control temporal para nadie."""
        con_multi = pd.concat(
            [
                datos,
                inventario([{
                    "patch_id": "a_s2_9", "inventory": "a", "annotated": True, "n_events": 4,
                    "event_date": None, "lat": -20.002, "lon": 32.002,
                }]),
            ],
            ignore_index=True,
        )
        got = assign_reference_dates(con_multi).set_index("patch_id")
        assert got.loc["a_s2_2", "matched_patch_id"] == "a_s2_1"

    def test_no_muta_el_dataframe_de_entrada(self, datos):
        antes = datos.copy()
        assign_reference_dates(datos)
        pd.testing.assert_frame_equal(datos, antes)
