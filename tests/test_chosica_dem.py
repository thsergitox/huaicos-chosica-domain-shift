"""Degradación de un DEM fino a la grilla de la red.

El DEM local de Chosica (RO-MDT-R2.tif) tiene 0.5 m de paso; el entrenamiento vio
WorldDEM-30 replicado a 10 m. Llevar 0.5 m a 10 m con la media aritmética de rasterio
promediaría el nodata -9999 dentro del bloque y hundiría celdas enteras cientos de
metros sin avisar. De ahí que la agregación sea explícita.
"""

import numpy as np
import pytest

from huaicos.chosica.dem import block_average


class TestBlockAverage:
    def test_dem_constante_queda_igual(self):
        dem = np.full((20, 20), 1200.0)
        got = block_average(dem, factor=4)
        assert got.shape == (5, 5)
        assert got == pytest.approx(1200.0)

    def test_promedia_el_bloque(self):
        dem = np.array([[0.0, 2.0], [4.0, 6.0]])
        assert block_average(dem, factor=2) == pytest.approx(np.array([[3.0]]))

    def test_factor_uno_es_identidad(self):
        dem = np.arange(9, dtype=np.float64).reshape(3, 3)
        assert block_average(dem, factor=1) == pytest.approx(dem)

    def test_el_nodata_no_entra_en_el_promedio(self):
        """Sin esto, un solo -9999 en un bloque de 20x20 baja la celda 25 m."""
        dem = np.array([[1000.0, 1000.0], [1000.0, -9999.0]])
        assert block_average(dem, factor=2, nodata=-9999.0) == pytest.approx(np.array([[1000.0]]))

    def test_bloque_enteramente_nodata_da_nan(self):
        """Inventar una altura donde no hay dato es peor que declararla ausente."""
        dem = np.full((2, 2), -9999.0)
        got = block_average(dem, factor=2, nodata=-9999.0)
        assert np.isnan(got).all()

    def test_los_nan_de_entrada_tambien_se_ignoran(self):
        dem = np.array([[1000.0, np.nan], [1000.0, 1000.0]])
        assert block_average(dem, factor=2) == pytest.approx(np.array([[1000.0]]))

    def test_forma_no_multiplo_falla(self):
        """Recortar en silencio desalinearía el DEM respecto de las bandas."""
        with pytest.raises(ValueError, match="múltiplo"):
            block_average(np.zeros((21, 20)), factor=4)

    def test_factor_no_positivo_falla(self):
        with pytest.raises(ValueError, match="factor"):
            block_average(np.zeros((4, 4)), factor=0)

    def test_rechaza_dem_no_2d(self):
        with pytest.raises(ValueError, match="2D"):
            block_average(np.zeros((3, 4, 4)), factor=2)

    def test_devuelve_float32(self):
        assert block_average(np.zeros((4, 4), dtype=np.int16), factor=2).dtype == np.float32
