"""Corte de un AOI continuo en los patches de 128x128 que espera la U-Net.

Los patches de Sen12Landslides son recortes independientes; un AOI de Chosica es un
lienzo continuo. El único requisito duro es que ningún patch quede incompleto: la U-Net
rechaza lados no divisibles por 16 y rellenar con ceros metería un borde artificial que
el modelo nunca vio en entrenamiento.
"""

import numpy as np
import pytest

from huaicos.chosica.grid import cut_patches, tile_origins


class TestTileOrigins:
    def test_multiplo_exacto_sin_solape(self):
        got = tile_origins(height_px=256, width_px=256, patch_px=128)
        assert got == [(0, 0), (0, 128), (128, 0), (128, 128)]

    def test_el_ultimo_patch_se_pega_al_borde(self):
        """Con 300 px y patches de 128 el resto es 44: en vez de descartarlo o rellenar
        con ceros, el último patch arranca en 172 y solapa con el anterior."""
        got = tile_origins(height_px=300, width_px=128, patch_px=128)
        assert [f for f, _ in got] == [0, 128, 172]

    def test_no_se_repiten_origenes(self):
        got = tile_origins(height_px=384, width_px=384, patch_px=128)
        assert len(got) == len(set(got)) == 9

    def test_stride_menor_produce_solape(self):
        got = tile_origins(height_px=256, width_px=128, patch_px=128, stride_px=64)
        assert [f for f, _ in got] == [0, 64, 128]

    def test_todos_los_patches_entran_en_el_lienzo(self):
        got = tile_origins(height_px=507, width_px=331, patch_px=128, stride_px=96)
        assert all(0 <= f <= 507 - 128 and 0 <= c <= 331 - 128 for f, c in got)

    def test_el_lienzo_queda_cubierto_entero(self):
        alto, ancho = 507, 331
        cubierto = np.zeros((alto, ancho), dtype=bool)
        for f, c in tile_origins(height_px=alto, width_px=ancho, patch_px=128):
            cubierto[f : f + 128, c : c + 128] = True
        assert cubierto.all()

    def test_lienzo_mas_chico_que_el_patch_falla(self):
        with pytest.raises(ValueError, match="más chico"):
            tile_origins(height_px=100, width_px=256, patch_px=128)

    def test_stride_no_positivo_falla(self):
        with pytest.raises(ValueError, match="stride"):
            tile_origins(height_px=256, width_px=256, patch_px=128, stride_px=0)


class TestCutPatches:
    def test_forma_de_salida(self):
        campo = np.zeros((14, 256, 256), dtype=np.float32)
        origenes = tile_origins(height_px=256, width_px=256, patch_px=128)
        got = cut_patches(campo, origenes, patch_px=128)
        assert got.shape == (4, 14, 128, 128)

    def test_conserva_los_valores_del_lienzo(self):
        campo = np.arange(2 * 256 * 256, dtype=np.float32).reshape(2, 256, 256)
        got = cut_patches(campo, [(128, 0)], patch_px=128)
        assert np.array_equal(got[0], campo[:, 128:256, 0:128])

    def test_rechaza_lienzo_que_no_sea_chw(self):
        with pytest.raises(ValueError, match="C, H, W"):
            cut_patches(np.zeros((256, 256)), [(0, 0)], patch_px=128)

    def test_rechaza_origen_fuera_del_lienzo(self):
        with pytest.raises(ValueError, match="fuera"):
            cut_patches(np.zeros((3, 256, 256)), [(200, 0)], patch_px=128)
