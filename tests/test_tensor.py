import numpy as np
import pytest

from huaicos.features.tensor import (
    CLIMATE_CHANNELS,
    SPATIAL_CHANNELS,
    build_spatial_tensor,
    expand_climate_channels,
)


class TestSpatialChannels:
    def test_son_catorce_en_el_orden_del_documento(self):
        assert len(SPATIAL_CHANNELS) == 14
        assert SPATIAL_CHANNELS[:10] == (
            "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12",
        )
        assert SPATIAL_CHANNELS[10:] == ("DEM", "slope", "NDVI", "NDMI")

    def test_los_climaticos_completan_veinte(self):
        assert len(CLIMATE_CHANNELS) == 6
        assert len(SPATIAL_CHANNELS) + len(CLIMATE_CHANNELS) == 20


class TestBuildSpatialTensor:
    def test_forma_y_dtype(self, patch_anotado):
        tensor, mask = build_spatial_tensor(patch_anotado, frame_index=8)
        assert tensor.shape == (14, 128, 128)
        assert tensor.dtype == np.float32
        assert mask.shape == (128, 128)
        assert mask.dtype == np.uint8

    def test_la_mascara_es_binaria(self, patch_anotado):
        _, mask = build_spatial_tensor(patch_anotado, frame_index=8)
        assert set(np.unique(mask)) <= {0, 1}
        assert mask.sum() == 89

    def test_usa_el_frame_pedido_y_no_otro(self, patch_anotado):
        """Si tomara siempre el mismo frame, el control de fuga temporal sería ficticio."""
        t0, _ = build_spatial_tensor(patch_anotado, frame_index=0)
        t8, _ = build_spatial_tensor(patch_anotado, frame_index=8)
        assert not np.allclose(t0[:10], t8[:10])

    def test_el_dem_no_depende_del_frame(self, patch_anotado):
        """DEM es constante en el tiempo (verificado en los archivos reales)."""
        i_dem = SPATIAL_CHANNELS.index("DEM")
        t0, _ = build_spatial_tensor(patch_anotado, frame_index=0)
        t8, _ = build_spatial_tensor(patch_anotado, frame_index=8)
        assert np.allclose(t0[i_dem], t8[i_dem])

    def test_ndvi_y_ndmi_quedan_en_su_escala_fisica(self, patch_anotado):
        tensor, _ = build_spatial_tensor(patch_anotado, frame_index=8)
        for nombre in ("NDVI", "NDMI"):
            canal = tensor[SPATIAL_CHANNELS.index(nombre)]
            assert canal.min() >= -1.0 and canal.max() <= 1.0

    def test_la_pendiente_esta_en_grados(self, patch_anotado):
        canal = build_spatial_tensor(patch_anotado, frame_index=8)[0][
            SPATIAL_CHANNELS.index("slope")
        ]
        assert canal.min() >= 0.0 and canal.max() < 90.0

    def test_ndvi_se_calcula_con_b08_y_b04(self, patch_anotado):
        tensor, _ = build_spatial_tensor(patch_anotado, frame_index=8)
        b08 = tensor[SPATIAL_CHANNELS.index("B08")]
        b04 = tensor[SPATIAL_CHANNELS.index("B04")]
        esperado = (b08 - b04) / (b08 + b04)
        assert np.allclose(tensor[SPATIAL_CHANNELS.index("NDVI")], esperado, atol=1e-5)

    def test_sin_nan_ni_inf(self, patch_anotado):
        tensor, _ = build_spatial_tensor(patch_anotado, frame_index=8)
        assert np.isfinite(tensor).all()

    def test_las_bandas_conservan_las_cuentas_digitales_crudas(self, patch_anotado):
        """La normalización se aplica en el Dataset con estadísticas de train, no acá.
        Cachear normalizado obligaría a rehacer 2.5 GB para cambiar la normalización."""
        tensor, _ = build_spatial_tensor(patch_anotado, frame_index=8)
        b02 = tensor[SPATIAL_CHANNELS.index("B02")]
        assert b02.max() > 100  # DN, no z-score

    def test_rechaza_frame_fuera_de_rango(self, patch_anotado):
        with pytest.raises(ValueError, match="rango"):
            build_spatial_tensor(patch_anotado, frame_index=99)


class TestExpandClimateChannels:
    def test_forma_y_valor_constante(self):
        clima = {c: float(i) for i, c in enumerate(CLIMATE_CHANNELS)}
        got = expand_climate_channels(clima, shape=(128, 128))
        assert got.shape == (6, 128, 128)
        for i in range(6):
            assert got[i] == pytest.approx(float(i))

    def test_respeta_el_orden_declarado(self):
        clima = dict.fromkeys(CLIMATE_CHANNELS, 0.0)
        clima["rain7d"] = 99.0
        got = expand_climate_channels(clima, shape=(4, 4))
        assert got[CLIMATE_CHANNELS.index("rain7d")] == pytest.approx(99.0)

    def test_los_nan_se_propagan_para_poder_detectarlos(self):
        """Un patch sin clima debe ser detectable aguas abajo, no imputado en silencio."""
        clima = dict.fromkeys(CLIMATE_CHANNELS, float("nan"))
        got = expand_climate_channels(clima, shape=(4, 4))
        assert np.isnan(got).all()

    def test_falla_si_falta_una_variable(self):
        with pytest.raises(KeyError):
            expand_climate_channels({"rain24": 1.0}, shape=(4, 4))
