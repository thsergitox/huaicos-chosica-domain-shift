"""Armonización radiométrica de productos Sentinel-2 L2A ajenos a Sen12Landslides.

Contexto medido (no supuesto): sobre el mismo desierto de 2x2 km al oeste de Chosica,
la mediana de B04 da 2522/2430 DN en escenas de baseline 03.01 y 2448/2432/2448 DN en
escenas de baseline 05.11 servidas por Earth Search de Element84. No hay brecha de
1000 DN, así que **esa fuente ya restó el offset** y volver a restarlo correría el
dominio 1000 DN en la dirección equivocada.

De ahí que la decisión no pueda depender sólo de la fecha: depende del metadato
`earthsearch:boa_offset_applied` del propio ítem y, sólo si falta, de la baseline.
"""

import numpy as np
import pytest

from huaicos.chosica.harmonize import (
    BOA_OFFSET_DN,
    REFLECTANCE_MAX,
    harmonize_reflectance,
    offset_pending,
)


class TestOffsetPending:
    def test_si_el_proveedor_ya_lo_aplico_no_se_resta(self):
        """El caso de Earth Search post-2022: `boa_offset_applied` viene en True."""
        assert offset_pending(offset_applied=True, processing_baseline="05.11") is False

    def test_baseline_vieja_sin_aplicar_no_lleva_offset(self):
        """Antes de 04.00 el producto no tiene offset que restar."""
        assert offset_pending(offset_applied=False, processing_baseline="03.01") is False

    def test_baseline_04_00_sin_aplicar_si_lleva_offset(self):
        """04.00 es exactamente donde ESA introduce el desplazamiento."""
        assert offset_pending(offset_applied=False, processing_baseline="04.00") is True

    def test_baseline_posterior_sin_aplicar_si_lleva_offset(self):
        assert offset_pending(offset_applied=False, processing_baseline="05.09") is True

    def test_baseline_00_01_es_reprocesado_antiguo(self):
        """Los ítems de 2017 traen `00.01` y no llevan offset."""
        assert offset_pending(offset_applied=False, processing_baseline="00.01") is False

    def test_sin_metadato_del_proveedor_decide_la_baseline(self):
        assert offset_pending(offset_applied=None, processing_baseline="05.09") is True
        assert offset_pending(offset_applied=None, processing_baseline="03.01") is False

    def test_sin_ningun_metadato_falla_en_vez_de_adivinar(self):
        """Adivinar acá corre el dominio 1000 DN sin dejar rastro."""
        with pytest.raises(ValueError, match="baseline"):
            offset_pending(offset_applied=None, processing_baseline=None)

    def test_baseline_ilegible_falla(self):
        with pytest.raises(ValueError, match="baseline"):
            offset_pending(offset_applied=None, processing_baseline="N/A")


class TestHarmonizeReflectance:
    def test_resta_el_offset_cuando_corresponde(self):
        bandas = np.array([[1500.0, 2500.0]], dtype=np.float32)
        got = harmonize_reflectance(bandas, subtract_offset=True)
        assert got == pytest.approx(np.array([[500.0, 1500.0]]))

    def test_no_resta_nada_cuando_no_corresponde(self):
        bandas = np.array([[1500.0, 2500.0]], dtype=np.float32)
        got = harmonize_reflectance(bandas, subtract_offset=False)
        assert got == pytest.approx(np.array([[1500.0, 2500.0]]))

    def test_acota_por_abajo_en_cero(self):
        """Restar el offset a un píxel oscuro da negativo; Sen12Landslides tiene min 0."""
        got = harmonize_reflectance(np.array([300.0]), subtract_offset=True)
        assert got == pytest.approx([0.0])

    def test_acota_por_arriba_en_10000(self):
        got = harmonize_reflectance(np.array([12000.0]), subtract_offset=False)
        assert got == pytest.approx([float(REFLECTANCE_MAX)])

    def test_devuelve_float32(self):
        got = harmonize_reflectance(np.array([[1500]], dtype=np.uint16), subtract_offset=True)
        assert got.dtype == np.float32

    def test_no_muta_la_entrada(self):
        bandas = np.array([2000.0, 3000.0])
        copia = bandas.copy()
        harmonize_reflectance(bandas, subtract_offset=True)
        assert bandas == pytest.approx(copia)

    def test_el_offset_declarado_es_el_de_esa(self):
        assert BOA_OFFSET_DN == 1000
        assert REFLECTANCE_MAX == 10000

    def test_preserva_la_forma(self):
        bandas = np.zeros((10, 128, 128), dtype=np.uint16)
        assert harmonize_reflectance(bandas, subtract_offset=True).shape == (10, 128, 128)
