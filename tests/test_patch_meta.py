import numpy as np
import pytest

from huaicos.dataset.patch_meta import PatchMeta, pre_event_index, read_patch_meta


def fechas(*iso: str) -> np.ndarray:
    return np.array([np.datetime64(s) for s in iso])


class TestPreEventIndex:
    """`pre_post_dates` son ÍNDICES, no conteos. Verificado en chimanimani_s2_1002:
    event_date=2019-03-15, pre=8, post=9, time[8]=2019-03-10, time[9]=2019-03-20."""

    def test_devuelve_el_indice_declarado_cuando_es_consistente(self):
        times = fechas(*[f"2019-03-{d:02d}" for d in (1, 3, 5, 7, 9, 11, 20, 22, 24)])
        # event 2019-03-12 => último pre es índice 5 (2019-03-11)
        assert pre_event_index(times, event_date="2019-03-12", declared_pre=5) == 5

    def test_ignora_el_indice_declarado_si_es_inconsistente(self):
        """Si el índice declarado apunta a un frame posterior al evento, se recalcula.
        Preferir el metadato por sobre las fechas sería aceptar fuga temporal."""
        times = fechas("2019-03-01", "2019-03-10", "2019-03-20", "2019-03-30")
        assert pre_event_index(times, event_date="2019-03-15", declared_pre=2) == 1

    def test_recalcula_cuando_no_hay_indice_declarado(self):
        times = fechas("2019-03-01", "2019-03-10", "2019-03-20")
        assert pre_event_index(times, event_date="2019-03-15", declared_pre=None) == 1

    def test_el_frame_del_dia_del_evento_no_cuenta_como_pre(self):
        """Regla conservadora: una imagen del mismo día podría ser posterior al huaico."""
        times = fechas("2019-03-01", "2019-03-15", "2019-03-20")
        assert pre_event_index(times, event_date="2019-03-15", declared_pre=1) == 0

    def test_sin_frames_previos_devuelve_none(self):
        times = fechas("2019-03-20", "2019-03-25")
        assert pre_event_index(times, event_date="2019-03-15", declared_pre=0) is None


class TestParseoDeAtributosSucios:
    """Casos que aparecieron al escanear los 13,628 archivos reales."""

    @pytest.mark.parametrize("basura", ["None", "none", "nan", "NaN", "None,None", " "])
    def test_los_centinelas_de_ausencia_no_cuentan_como_fecha(self, tmp_path, basura):
        from tests.conftest import FECHAS_ANOTADO, _construir_patch

        ruta = _construir_patch(
            tmp_path / f"italy_s2_9.nc",
            fechas=FECHAS_ANOTADO,
            positivos=10,
            attrs={
                "event_date": basura,
                "date_confidence": basura,
                "pre_post_dates": "",
                "annotated": "True",
                "satellite": "s2",
                "center_lat": 7790720.0,
                "center_lon": 480640.0,
                "crs": "EPSG:32736",
            },
        )
        meta = read_patch_meta(ruta)
        assert meta.n_events == 0
        assert meta.event_date is None
        assert meta.pre_index is None
        assert meta.date_confidence_min is None


class TestReadPatchMeta:
    def test_lee_los_atributos_de_un_patch_anotado(self, patch_anotado):
        meta = read_patch_meta(patch_anotado)
        assert isinstance(meta, PatchMeta)
        assert meta.patch_id == "chimanimani_s2_1002"
        assert meta.inventory == "chimanimani"
        assert meta.annotated is True
        assert meta.event_date == "2019-03-15"
        assert meta.declared_pre == 8
        assert meta.declared_post == 9
        assert meta.n_times == 15
        assert meta.crs == "EPSG:32736"
        assert meta.n_events == 1

    def test_reproyecta_el_centro_a_wgs84(self, patch_anotado):
        """center_lat/center_lon del .nc son UTM proyectadas, NO lat/lon.
        chimanimani cae en la frontera Zimbabue-Mozambique."""
        meta = read_patch_meta(patch_anotado)
        assert meta.lon == pytest.approx(32.815, abs=0.01)
        assert meta.lat == pytest.approx(-19.980, abs=0.01)

    def test_cuenta_los_pixeles_positivos_de_la_mascara(self, patch_anotado):
        meta = read_patch_meta(patch_anotado)
        assert meta.positive_pixels == 89

    def test_la_mascara_es_estatica_en_el_tiempo(self, patch_anotado):
        meta = read_patch_meta(patch_anotado)
        assert meta.mask_is_static is True

    def test_resuelve_el_indice_pre_evento(self, patch_anotado):
        meta = read_patch_meta(patch_anotado)
        assert meta.pre_index == 8

    def test_registra_la_confianza_de_la_fecha(self, patch_anotado):
        meta = read_patch_meta(patch_anotado)
        assert meta.date_confidence_min == pytest.approx(1.0)

    def test_patch_multievento_no_recibe_fecha_primaria(self, patch_multievento):
        """El 19% de los anotados tiene varios eventos y su MASK es la UNIÓN de
        deslizamientos separados por años. No existe una sola ventana de lluvia que la
        explique, así que no se inventa una fecha primaria: se marca y se excluye del
        experimento climático."""
        meta = read_patch_meta(patch_multievento)
        assert meta.n_events == 6
        assert meta.event_date is None
        assert meta.pre_index is None
        assert meta.annotated is True

    def test_patch_multievento_conserva_todas_las_fechas(self, patch_multievento):
        meta = read_patch_meta(patch_multievento)
        assert len(meta.event_dates) == 6
        assert "2016-10-03" in meta.event_dates
        assert "2022-01-30" in meta.event_dates

    def test_patch_multievento_reporta_la_confianza_minima(self, patch_multievento):
        """Las listas de event_date y date_confidence no están alineadas posicionalmente
        (hay patches con 6 fechas y 8 confianzas), así que sólo se resume el mínimo."""
        meta = read_patch_meta(patch_multievento)
        assert meta.date_confidence_min == pytest.approx(0.4176, abs=1e-3)

    def test_patch_no_anotado_no_explota_y_marca_los_faltantes(self, patch_no_anotado):
        """Los no anotados traen event_date='' y pre_post_dates=''. Se usan como
        negativos, así que leerlos tiene que funcionar sin fecha de evento."""
        meta = read_patch_meta(patch_no_anotado)
        assert meta.annotated is False
        assert meta.event_date is None
        assert meta.declared_pre is None
        assert meta.pre_index is None
        assert meta.positive_pixels == 0
        assert meta.lon is not None and meta.lat is not None
