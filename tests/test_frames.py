import numpy as np
import pytest

from huaicos.features.frames import (
    NODATA_SCL,
    UNUSABLE_SCL,
    select_post_event_frame,
    select_pre_event_frame,
    unusable_fraction,
)

H = W = 8


def cubo_scl(clases_por_frame: list[int]) -> np.ndarray:
    return np.stack([np.full((H, W), c, dtype=np.int16) for c in clases_por_frame])


class TestUnusableFraction:
    def test_vegetacion_limpia_es_cero(self):
        assert unusable_fraction(np.full((H, W), 4, dtype=np.int16)) == pytest.approx(0.0)

    def test_nube_alta_es_uno(self):
        assert unusable_fraction(np.full((H, W), 9, dtype=np.int16)) == pytest.approx(1.0)

    def test_el_255_cuenta_como_inutilizable(self):
        """Verificado en los archivos reales: SCL trae 255 como nodata además de 2-8."""
        assert NODATA_SCL in UNUSABLE_SCL
        assert unusable_fraction(np.full((H, W), NODATA_SCL, dtype=np.int16)) == pytest.approx(1.0)

    def test_la_sombra_topografica_no_se_descarta(self):
        """La clase 2 es sombra por relieve y es masiva en terreno montañoso, que es
        justo donde ocurren los deslizamientos. Descartarla vaciaría el dataset."""
        assert 2 not in UNUSABLE_SCL
        assert unusable_fraction(np.full((H, W), 2, dtype=np.int16)) == pytest.approx(0.0)

    def test_mezcla_da_la_proporcion(self):
        frame = np.full((H, W), 4, dtype=np.int16)
        frame[:2, :] = 9  # 2 de 8 filas nubladas
        assert unusable_fraction(frame) == pytest.approx(0.25)


class TestSelectPreEventFrame:
    def test_elige_el_frame_previo_menos_nublado(self):
        scl = cubo_scl([9, 4, 9, 9, 9])  # sólo el índice 1 está limpio
        idx, frac = select_pre_event_frame(scl, pre_index=3)
        assert idx == 1
        assert frac == pytest.approx(0.0)

    def test_nunca_elige_un_frame_posterior_al_evento(self):
        """NO NEGOCIABLE: el frame post-evento tiene la cicatriz visible. Elegirlo
        convierte la tarea en copiar la respuesta."""
        scl = cubo_scl([9, 9, 9, 9, 4])  # el limpio es el 4, posterior a pre_index=3
        idx, _ = select_pre_event_frame(scl, pre_index=3)
        assert idx <= 3

    def test_el_frame_pre_index_si_es_elegible(self):
        scl = cubo_scl([9, 9, 9, 4, 4])
        idx, _ = select_pre_event_frame(scl, pre_index=3)
        assert idx == 3

    def test_ante_empate_elige_el_mas_cercano_al_evento(self):
        """Con igual calidad, la imagen más próxima al evento describe mejor el estado
        del terreno inmediatamente antes de la falla."""
        scl = cubo_scl([4, 4, 4, 4])
        idx, _ = select_pre_event_frame(scl, pre_index=3)
        assert idx == 3

    def test_sin_indice_pre_evento_devuelve_none(self):
        scl = cubo_scl([4, 4, 4])
        assert select_pre_event_frame(scl, pre_index=None) == (None, None)

    def test_devuelve_el_mejor_disponible_aunque_este_nublado(self):
        """No filtra por su cuenta: devuelve la fracción para que quien llama decida
        si descarta el patch. Filtrar acá esconderia cuántos patches se pierden."""
        scl = cubo_scl([9, 9, 9])
        idx, frac = select_pre_event_frame(scl, pre_index=2)
        assert idx is not None
        assert frac == pytest.approx(1.0)

    def test_indice_pre_evento_cero_es_valido(self):
        scl = cubo_scl([4, 9, 9])
        idx, frac = select_pre_event_frame(scl, pre_index=0)
        assert idx == 0
        assert frac == pytest.approx(0.0)

    def test_rechaza_cubo_no_3d(self):
        with pytest.raises(ValueError, match="3D"):
            select_pre_event_frame(np.full((H, W), 4, dtype=np.int16), pre_index=0)

    def test_rechaza_indice_fuera_de_rango(self):
        with pytest.raises(ValueError, match="rango"):
            select_pre_event_frame(cubo_scl([4, 4]), pre_index=5)


class TestSelectPostEventFrame:
    """Espejo de la selección pre-evento, para el experimento de control.

    Sirve para medir cuánto del bajo rendimiento viene de la TAREA (predecir desde el
    frame anterior) y cuánto de la implementación: con el frame post-evento la cicatriz
    está en la entrada y la tarea pasa a ser detección, que es la del benchmark publicado.
    """

    def test_elige_el_frame_post_mas_limpio(self):
        scl = np.full((6, 8, 8), 4, dtype=np.int16)
        scl[3] = 9  # nube densa en el primer post
        got, frac = select_post_event_frame(scl, post_index=3)
        assert got == 4
        assert frac == pytest.approx(0.0)

    def test_ante_empate_gana_el_mas_cercano_al_evento(self):
        """La cicatriz más fresca es la menos revegetada: gana el post más temprano."""
        scl = np.full((6, 8, 8), 4, dtype=np.int16)
        got, _ = select_post_event_frame(scl, post_index=2)
        assert got == 2

    def test_nunca_devuelve_un_frame_anterior_al_evento(self):
        """Un frame pre como 'post' invertiría la tarea sin que se note."""
        scl = np.full((6, 8, 8), 9, dtype=np.int16)
        scl[0] = 4  # el más limpio de todos es PRE
        got, _ = select_post_event_frame(scl, post_index=3)
        assert got >= 3

    def test_sin_indice_post_devuelve_none(self):
        scl = np.full((6, 8, 8), 4, dtype=np.int16)
        assert select_post_event_frame(scl, post_index=None) == (None, None)

    def test_indice_fuera_de_rango_falla(self):
        scl = np.full((6, 8, 8), 4, dtype=np.int16)
        with pytest.raises(ValueError, match="fuera de rango"):
            select_post_event_frame(scl, post_index=6)

    def test_rechaza_scl_no_3d(self):
        with pytest.raises(ValueError, match="3D"):
            select_post_event_frame(np.zeros((8, 8)), post_index=0)
