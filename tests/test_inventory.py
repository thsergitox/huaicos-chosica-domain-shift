import shutil

import pandas as pd

import pytest

from huaicos.dataset.inventory import build_inventory, verify_pre_post_semantics


@pytest.fixture
def carpeta_patches(tmp_path, patch_anotado, patch_no_anotado):
    destino = tmp_path / "patches"
    destino.mkdir()
    for p in (patch_anotado, patch_no_anotado):
        shutil.copy(p, destino / p.name)
    return destino


class TestBuildInventory:
    def test_una_fila_por_patch(self, carpeta_patches):
        got = build_inventory(carpeta_patches)
        assert len(got) == 2
        assert set(got["patch_id"]) == {"chimanimani_s2_1002", "chimanimani_s2_1000"}

    def test_trae_las_columnas_que_consume_el_pipeline(self, carpeta_patches):
        got = build_inventory(carpeta_patches)
        esperadas = {
            "patch_id", "path", "inventory", "annotated", "event_date",
            "declared_pre", "pre_index", "lon", "lat", "crs",
            "positive_pixels", "mask_is_static", "n_times",
        }
        assert esperadas <= set(got.columns)

    def test_ordena_por_patch_id_para_ser_reproducible(self, carpeta_patches):
        got = build_inventory(carpeta_patches)
        assert list(got["patch_id"]) == sorted(got["patch_id"])

    def test_marca_el_split_oficial_y_deja_nulo_a_los_de_afuera(self, carpeta_patches):
        """Los patches fuera de S12LS-LD quedan sin split oficial: son los negativos,
        y su partición la define el protocolo leave-inventory-out."""
        got = build_inventory(
            carpeta_patches, official_splits={"chimanimani_s2_1002": "train"}
        ).set_index("patch_id")
        assert got.loc["chimanimani_s2_1002", "official_split"] == "train"
        assert pd.isna(got.loc["chimanimani_s2_1000", "official_split"])

    def test_falla_si_la_carpeta_no_tiene_patches(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            build_inventory(tmp_path)


class TestVerifyPrePostSemantics:
    def test_reporta_coincidencia_total_cuando_los_indices_son_correctos(self, carpeta_patches):
        inv = build_inventory(carpeta_patches)
        got = verify_pre_post_semantics(inv)
        assert got["n_anotados"] == 1
        assert got["coinciden"] == 1
        assert got["tasa"] == pytest.approx(1.0)

    def test_detecta_discrepancias(self, carpeta_patches):
        inv = build_inventory(carpeta_patches)
        inv.loc[inv.annotated, "declared_pre"] = 3  # el correcto es 8
        got = verify_pre_post_semantics(inv)
        assert got["coinciden"] == 0
        assert got["tasa"] == pytest.approx(0.0)
        assert got["discrepancias"] == [("chimanimani_s2_1002", 3, 8)]

    def test_ignora_los_no_anotados(self, carpeta_patches):
        inv = build_inventory(carpeta_patches)
        got = verify_pre_post_semantics(inv)
        assert got["n_anotados"] == 1  # el no anotado no entra en el denominador
