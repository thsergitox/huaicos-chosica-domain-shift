import numpy as np
import pytest

from huaicos.features.indices import normalized_difference, ndmi, ndvi


class TestNormalizedDifference:
    def test_valor_conocido(self):
        # (10 - 4) / (10 + 4) = 0.428571...
        got = normalized_difference(np.array([10.0]), np.array([4.0]))
        assert got == pytest.approx([6 / 14])

    def test_rango_acotado_en_menos_uno_uno(self):
        rng = np.random.default_rng(42)
        a = rng.uniform(0, 10000, 500)
        b = rng.uniform(0, 10000, 500)
        got = normalized_difference(a, b)
        assert got.min() >= -1.0 and got.max() <= 1.0

    def test_denominador_cero_da_cero_no_nan(self):
        """Píxeles de nodata dan 0+0 en el denominador. Un NaN acá envenena la loss."""
        got = normalized_difference(np.array([0.0]), np.array([0.0]))
        assert got == pytest.approx([0.0])
        assert not np.isnan(got).any()

    def test_bandas_negativas_igual_no_producen_nan(self):
        got = normalized_difference(np.array([-5.0, 3.0]), np.array([5.0, -3.0]))
        assert not np.isnan(got).any()

    def test_preserva_forma_2d(self):
        a = np.ones((128, 128)) * 3000
        b = np.ones((128, 128)) * 1000
        got = normalized_difference(a, b)
        assert got.shape == (128, 128)
        assert got == pytest.approx(0.5)

    def test_devuelve_float32(self):
        """El tensor final es float32; convertir acá evita un upcast silencioso a float64."""
        got = normalized_difference(np.array([10], dtype=np.int16), np.array([4], dtype=np.int16))
        assert got.dtype == np.float32


class TestNdvi:
    def test_usa_b08_y_b04(self):
        b08 = np.array([3000.0])
        b04 = np.array([1000.0])
        assert ndvi(b08=b08, b04=b04) == pytest.approx([0.5])

    def test_vegetacion_sana_es_positiva_suelo_desnudo_cercano_a_cero(self):
        veg = ndvi(b08=np.array([4000.0]), b04=np.array([500.0]))
        suelo = ndvi(b08=np.array([1500.0]), b04=np.array([1400.0]))
        assert veg > 0.7
        assert abs(suelo) < 0.1


class TestNdmi:
    def test_usa_b08_y_b11(self):
        b08 = np.array([3000.0])
        b11 = np.array([1000.0])
        assert ndmi(b08=b08, b11=b11) == pytest.approx([0.5])

    def test_no_es_lo_mismo_que_ndvi_con_las_mismas_bandas(self):
        """Regresión: confundir B11 con B04 es el error clásico acá."""
        b08, b04, b11 = np.array([3000.0]), np.array([1000.0]), np.array([2000.0])
        assert ndmi(b08=b08, b11=b11) != pytest.approx(ndvi(b08=b08, b04=b04))
