import numpy as np
import pytest

from huaicos.features.terrain import slope_degrees

PIXEL_M = 10.0  # resolución armonizada de Sen12Landslides


class TestSlopeDegrees:
    def test_terreno_plano_da_cero(self):
        dem = np.full((16, 16), 1200.0)
        assert slope_degrees(dem, pixel_size_m=PIXEL_M) == pytest.approx(0.0)

    def test_plano_inclinado_45_grados(self):
        """Subida de 10 m por cada píxel de 10 m => exactamente 45°."""
        dem = np.tile(np.arange(16, dtype=np.float64) * PIXEL_M, (16, 1))
        got = slope_degrees(dem, pixel_size_m=PIXEL_M)
        interior = got[1:-1, 1:-1]
        assert interior == pytest.approx(45.0, abs=1e-6)

    def test_plano_inclinado_conocido_no_45(self):
        """Subida de 5 m por píxel de 10 m => atan(0.5) = 26.565°."""
        dem = np.tile(np.arange(16, dtype=np.float64) * 5.0, (16, 1))
        got = slope_degrees(dem, pixel_size_m=PIXEL_M)
        assert got[1:-1, 1:-1] == pytest.approx(np.degrees(np.arctan(0.5)), abs=1e-6)

    def test_es_invariante_a_la_direccion_de_la_pendiente(self):
        """La magnitud de la pendiente no depende de si sube en x o en y."""
        en_x = np.tile(np.arange(16, dtype=np.float64) * 5.0, (16, 1))
        en_y = en_x.T
        sx = slope_degrees(en_x, pixel_size_m=PIXEL_M)[1:-1, 1:-1]
        sy = slope_degrees(en_y, pixel_size_m=PIXEL_M)[1:-1, 1:-1]
        assert sx == pytest.approx(sy)

    def test_la_resolucion_importa(self):
        """El mismo DEM con píxeles más chicos es más empinado. Olvidar pixel_size_m
        es el error que hace que toda pendiente parezca suave."""
        dem = np.tile(np.arange(16, dtype=np.float64) * 5.0, (16, 1))
        gruesa = slope_degrees(dem, pixel_size_m=30.0)[8, 8]
        fina = slope_degrees(dem, pixel_size_m=10.0)[8, 8]
        assert fina > gruesa

    def test_acotada_entre_0_y_90(self):
        rng = np.random.default_rng(7)
        dem = rng.uniform(0, 3000, (64, 64))
        got = slope_degrees(dem, pixel_size_m=PIXEL_M)
        assert got.min() >= 0.0
        assert got.max() < 90.0

    def test_preserva_forma_y_es_float32(self):
        dem = np.zeros((128, 128), dtype=np.int16)
        got = slope_degrees(dem, pixel_size_m=PIXEL_M)
        assert got.shape == (128, 128)
        assert got.dtype == np.float32

    def test_rechaza_dem_no_2d(self):
        """El DEM del .nc viene como (time, y, x); pasarlo entero es un error real."""
        with pytest.raises(ValueError, match="2D"):
            slope_degrees(np.zeros((15, 128, 128)), pixel_size_m=PIXEL_M)

    def test_sin_posting_declarado_no_suaviza(self):
        """Por defecto el posting es igual al paso de grilla: gradiente puro."""
        dem = np.tile(np.arange(16, dtype=np.float64) * PIXEL_M, (16, 1))
        assert slope_degrees(dem, pixel_size_m=PIXEL_M)[8, 8] == pytest.approx(45.0)


class TestSlopeConDemRemuestreado:
    """El DEM de Sen12Landslides es Copernicus WorldDEM-30 replicado por vecino más
    cercano a la grilla de 10 m: verificado, pares adyacentes iguales en el 63 % (eje x)
    y 70 % (eje y) de los casos, o sea un bloque efectivo de ~3 px.

    El gradiente directo a 10 m sobre esa escalera da 0 dentro del bloque y un salto
    concentrado en el borde dividido por 10 m en vez de 30: sobreestima el borde y
    aplana el interior.
    """

    VERDAD = 20.0
    POSTING = 30.0
    FACTOR = 3

    @pytest.fixture
    def rampa_replicada(self):
        n = 44
        z = np.tile(
            np.arange(n, dtype=float) * self.POSTING * np.tan(np.radians(self.VERDAD)),
            (n, 1),
        )
        z = np.round(z)  # cuantización a metros enteros, como el int16 real
        return np.kron(z, np.ones((self.FACTOR, self.FACTOR)))[:128, :128]

    def _bandeado(self, s):
        core = s[4:-4, 4:-4]
        return np.abs(np.diff(core, axis=0)).mean() + np.abs(np.diff(core, axis=1)).mean()

    def test_recupera_la_pendiente_verdadera(self, rampa_replicada):
        s = slope_degrees(rampa_replicada, pixel_size_m=PIXEL_M, dem_posting_m=self.POSTING)
        assert s[4:-4, 4:-4].mean() == pytest.approx(self.VERDAD, abs=0.2)

    def test_elimina_el_bandeado(self, rampa_replicada):
        """Métrica directa del artefacto: energía de alta frecuencia."""
        crudo = slope_degrees(rampa_replicada, pixel_size_m=PIXEL_M)
        corregido = slope_degrees(
            rampa_replicada, pixel_size_m=PIXEL_M, dem_posting_m=self.POSTING
        )
        assert self._bandeado(corregido) < self._bandeado(crudo) / 20

    def test_el_gradiente_directo_infla_el_maximo(self, rampa_replicada):
        """Regresión del bug encontrado: sin corregir, el borde del bloque marca ~29°
        donde la pendiente real es 20°."""
        crudo = slope_degrees(rampa_replicada, pixel_size_m=PIXEL_M)
        assert crudo[4:-4, 4:-4].max() > self.VERDAD * 1.4

    def test_no_infla_el_maximo_al_corregir(self, rampa_replicada):
        s = slope_degrees(rampa_replicada, pixel_size_m=PIXEL_M, dem_posting_m=self.POSTING)
        assert s[4:-4, 4:-4].max() == pytest.approx(self.VERDAD, abs=0.5)

    def test_preserva_forma_y_dtype(self, rampa_replicada):
        s = slope_degrees(rampa_replicada, pixel_size_m=PIXEL_M, dem_posting_m=self.POSTING)
        assert s.shape == (128, 128) and s.dtype == np.float32

    def test_posting_menor_al_paso_de_grilla_es_un_error(self):
        """Un DEM más fino que la grilla no se puede haber replicado; es un error de uso."""
        with pytest.raises(ValueError, match="posting"):
            slope_degrees(np.zeros((16, 16)), pixel_size_m=10.0, dem_posting_m=5.0)
