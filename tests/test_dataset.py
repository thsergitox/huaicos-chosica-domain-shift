import numpy as np
import pytest
import torch

from huaicos.dataset.cache_dataset import (
    NORM_PHYSICAL,
    HuaicoDataset,
    NormStats,
    random_flip_rot90,
)
from huaicos.features.tensor import CLIMATE_CHANNELS, SPATIAL_CHANNELS

N, C, H, W = 12, len(SPATIAL_CHANNELS), 128, 128


@pytest.fixture
def datos():
    rng = np.random.default_rng(0)
    spatial = rng.uniform(0, 10000, (N, C, H, W)).astype(np.float16)
    masks = (rng.random((N, H, W)) > 0.97).astype(np.uint8)
    climate = rng.uniform(0, 100, (N, len(CLIMATE_CHANNELS))).astype(np.float32)
    return spatial, masks, climate


@pytest.fixture
def stats(datos):
    spatial, _, climate = datos
    return NormStats.from_train(spatial, climate, rows=np.arange(8))


class TestNormStats:
    def test_solo_usa_las_filas_de_train(self, datos):
        """§15: nunca calcular estadísticas usando test. Si las filas de val/test
        entraran, la normalización filtraría información del conjunto de evaluación."""
        spatial, _, climate = datos
        solo_train = NormStats.from_train(spatial, climate, rows=np.arange(8))
        todo = NormStats.from_train(spatial, climate, rows=np.arange(N))
        assert not np.allclose(solo_train.spatial_mean, todo.spatial_mean)

    def test_deja_ndvi_y_ndmi_en_su_escala_fisica(self, stats):
        """NDVI y NDMI ya viven en [-1, 1] y tienen significado físico; aplicarles
        z-score destruye esa interpretabilidad sin ganar nada."""
        for nombre in NORM_PHYSICAL:
            i = SPATIAL_CHANNELS.index(nombre)
            assert stats.spatial_mean[i] == pytest.approx(0.0)
            assert stats.spatial_std[i] == pytest.approx(1.0)

    def test_ningun_desvio_es_cero(self, datos):
        """Un canal constante daría desvío 0 y división por cero."""
        spatial, _, climate = datos
        spatial[:, 0] = 500.0
        stats = NormStats.from_train(spatial, climate, rows=np.arange(8))
        assert (stats.spatial_std > 0).all()
        assert (stats.climate_std > 0).all()

    def test_el_tamano_de_bloque_no_cambia_el_resultado(self, datos):
        """Las estadísticas se acumulan por bloques para no materializar el train
        entero: con negativos son 8,300 patches = 7.6 GB en float32. El resultado
        tiene que ser idéntico al de un solo bloque."""
        spatial, _, climate = datos
        rows = np.arange(10)
        de_una = NormStats.from_train(spatial, climate, rows=rows, chunk=1000)
        por_bloques = NormStats.from_train(spatial, climate, rows=rows, chunk=3)
        assert np.allclose(de_una.spatial_mean, por_bloques.spatial_mean, atol=1e-4)
        assert np.allclose(de_una.spatial_std, por_bloques.spatial_std, atol=1e-4)

    def test_coincide_con_el_calculo_directo(self, datos):
        spatial, _, climate = datos
        rows = np.arange(8)
        stats = NormStats.from_train(spatial, climate, rows=rows, chunk=3)
        directo = np.asarray(spatial[rows], dtype=np.float64)
        i = SPATIAL_CHANNELS.index("B02")
        assert stats.spatial_mean[i] == pytest.approx(directo[:, i].mean(), rel=1e-4)
        assert stats.spatial_std[i] == pytest.approx(directo[:, i].std(), rel=1e-3)

    def test_ida_y_vuelta_por_json(self, stats, tmp_path):
        ruta = tmp_path / "norm.json"
        stats.save(ruta)
        recuperado = NormStats.load(ruta)
        assert np.allclose(recuperado.spatial_mean, stats.spatial_mean)
        assert np.allclose(recuperado.climate_std, stats.climate_std)


class TestHuaicoDataset:
    def test_modelo_a_entrega_catorce_canales(self, datos, stats):
        spatial, masks, climate = datos
        ds = HuaicoDataset(spatial, masks, climate, rows=np.arange(8), norm=stats, use_climate=False)
        x, y = ds[0]
        assert x.shape == (14, H, W)
        assert y.shape == (1, H, W)

    def test_modelo_b_entrega_veinte_canales(self, datos, stats):
        spatial, masks, climate = datos
        ds = HuaicoDataset(spatial, masks, climate, rows=np.arange(8), norm=stats, use_climate=True)
        x, _ = ds[0]
        assert x.shape == (20, H, W)

    def test_los_seis_canales_climaticos_son_constantes_en_el_espacio(self, datos, stats):
        spatial, masks, climate = datos
        ds = HuaicoDataset(spatial, masks, climate, rows=np.arange(8), norm=stats, use_climate=True)
        x, _ = ds[0]
        for canal in x[14:]:
            assert canal.std().item() == pytest.approx(0.0, abs=1e-6)

    def test_los_catorce_primeros_canales_son_identicos_entre_a_y_b(self, datos, stats):
        """Requisito de la ablación: B debe ser A más el clima, sin ninguna otra
        diferencia en el preprocesamiento."""
        spatial, masks, climate = datos
        comun = dict(rows=np.arange(8), norm=stats)
        a = HuaicoDataset(spatial, masks, climate, use_climate=False, **comun)
        b = HuaicoDataset(spatial, masks, climate, use_climate=True, **comun)
        assert torch.allclose(a[3][0], b[3][0][:14])

    def test_normaliza_las_bandas_a_media_cercana_a_cero(self, datos, stats):
        spatial, masks, climate = datos
        ds = HuaicoDataset(spatial, masks, climate, rows=np.arange(8), norm=stats, use_climate=False)
        lote = torch.stack([ds[i][0] for i in range(8)])
        i_b02 = SPATIAL_CHANNELS.index("B02")
        assert abs(lote[:, i_b02].mean().item()) < 0.2

    def test_respeta_el_subconjunto_de_filas(self, datos, stats):
        spatial, masks, climate = datos
        ds = HuaicoDataset(spatial, masks, climate, rows=np.array([5, 7]), norm=stats, use_climate=False)
        assert len(ds) == 2
        assert torch.allclose(ds[0][1][0], torch.from_numpy(masks[5]).float())

    def test_sin_augmentation_es_determinista(self, datos, stats):
        spatial, masks, climate = datos
        ds = HuaicoDataset(spatial, masks, climate, rows=np.arange(8), norm=stats, use_climate=True)
        assert torch.allclose(ds[0][0], ds[0][0])

    def test_la_salida_es_float32_finita(self, datos, stats):
        spatial, masks, climate = datos
        ds = HuaicoDataset(spatial, masks, climate, rows=np.arange(8), norm=stats, use_climate=True)
        x, y = ds[0]
        assert x.dtype == torch.float32 and y.dtype == torch.float32
        assert torch.isfinite(x).all()

    def test_la_mascara_sigue_siendo_binaria(self, datos, stats):
        spatial, masks, climate = datos
        ds = HuaicoDataset(
            spatial, masks, climate, rows=np.arange(8), norm=stats, use_climate=True, augment=True
        )
        _, y = ds[0]
        assert set(torch.unique(y).tolist()) <= {0.0, 1.0}


class TestRandomFlipRot90:
    def test_imagen_y_mascara_reciben_la_misma_transformacion(self):
        """Si la máscara no acompaña a la imagen, cada muestra aumentada es una etiqueta
        equivocada. Es el bug clásico de augmentation en segmentación."""
        rng = np.random.default_rng(3)
        x = np.arange(2 * 4 * 4, dtype=np.float32).reshape(2, 4, 4)
        y = np.zeros((4, 4), dtype=np.float32)
        y[0, 0] = 1.0
        for semilla in range(12):
            xa, ya = random_flip_rot90(x, y, rng=np.random.default_rng(semilla))
            posicion = np.argwhere(ya == 1.0)[0]
            assert xa[0][tuple(posicion)] == x[0][0, 0]
        assert rng is not None

    def test_preserva_formas(self):
        x = np.zeros((14, 8, 8), dtype=np.float32)
        y = np.zeros((8, 8), dtype=np.float32)
        xa, ya = random_flip_rot90(x, y, rng=np.random.default_rng(0))
        assert xa.shape == (14, 8, 8) and ya.shape == (8, 8)

    def test_preserva_el_numero_de_pixeles_positivos(self):
        rng = np.random.default_rng(1)
        y = (rng.random((8, 8)) > 0.7).astype(np.float32)
        x = rng.random((3, 8, 8)).astype(np.float32)
        for semilla in range(8):
            _, ya = random_flip_rot90(x, y, rng=np.random.default_rng(semilla))
            assert ya.sum() == pytest.approx(y.sum())

    def test_genera_variedad(self):
        x = np.arange(4 * 4, dtype=np.float32).reshape(1, 4, 4)
        y = np.zeros((4, 4), dtype=np.float32)
        vistos = {
            random_flip_rot90(x, y, rng=np.random.default_rng(s))[0].tobytes()
            for s in range(40)
        }
        assert len(vistos) >= 4
