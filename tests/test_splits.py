import json

import pandas as pd
import pytest

from huaicos.dataset.splits import (
    leave_inventory_out_split,
    load_official_split,
    pick_holdout_inventories,
)


@pytest.fixture
def splits_json(tmp_path):
    payload = {
        "train": [
            {"id": "italy_1", "s2": "s2/italy_s2_1.nc", "pixel_annotated": 100, "inventory": "italy"},
            {"id": "china_9", "s2": "s2/china_s2_9.nc", "pixel_annotated": 60, "inventory": "china"},
        ],
        "val": [
            {"id": "italy_2", "s2": "s2/italy_s2_2.nc", "pixel_annotated": 200, "inventory": "italy"}
        ],
        "test": [
            {"id": "usa_3", "s2": "s2/usa_s2_3.nc", "pixel_annotated": 300, "inventory": "usa"}
        ],
    }
    ruta = tmp_path / "splits.json"
    ruta.write_text(json.dumps(payload))
    return ruta


def inventario(filas) -> pd.DataFrame:
    return pd.DataFrame(filas)


class TestLoadOfficialSplit:
    def test_mapea_patch_id_a_split(self, splits_json):
        got = load_official_split(splits_json)
        assert got["italy_s2_1"] == "train"
        assert got["italy_s2_2"] == "val"
        assert got["usa_s2_3"] == "test"

    def test_usa_el_nombre_de_archivo_no_el_campo_id(self, splits_json):
        """El campo `id` es 'italy_1' pero el archivo es 'italy_s2_1.nc'. Cruzar por
        `id` no encuentra ningún patch en disco."""
        got = load_official_split(splits_json)
        assert "italy_1" not in got

    def test_cubre_los_tres_splits(self, splits_json):
        assert sorted(set(load_official_split(splits_json).values())) == ["test", "train", "val"]


class TestPickHoldoutInventories:
    def test_elige_inventarios_chicos_para_dejar_afuera(self):
        """Dejar afuera `italy` (36% del dataset) tiraría el train a la basura.
        Se eligen los más chicos que sumen la fracción pedida."""
        inv = inventario(
            [{"inventory": "italy"}] * 1802
            + [{"inventory": "kyrgyzstan1"}] * 701
            + [{"inventory": "hokkaido"}] * 144
            + [{"inventory": "itogon"}] * 82
            + [{"inventory": "china"}] * 65
            + [{"inventory": "usa"}] * 28
        )
        test_inv, val_inv = pick_holdout_inventories(inv, test_frac=0.15, val_frac=0.10)
        assert "italy" not in test_inv and "italy" not in val_inv
        assert not (set(test_inv) & set(val_inv))
        assert test_inv and val_inv

    def test_es_determinista(self):
        inv = inventario([{"inventory": f"inv{i % 6}"} for i in range(600)])
        a = pick_holdout_inventories(inv, test_frac=0.2, val_frac=0.1)
        b = pick_holdout_inventories(inv, test_frac=0.2, val_frac=0.1)
        assert a == b

    def test_deja_al_menos_un_inventario_en_train(self):
        inv = inventario([{"inventory": "a"}] * 10 + [{"inventory": "b"}] * 10)
        test_inv, val_inv = pick_holdout_inventories(inv, test_frac=0.4, val_frac=0.4)
        usados = set(test_inv) | set(val_inv)
        assert usados != {"a", "b"}


class TestLeaveInventoryOutSplit:
    @pytest.fixture
    def inv(self):
        return inventario(
            [{"patch_id": f"italy_s2_{i}", "inventory": "italy"} for i in range(10)]
            + [{"patch_id": f"china_s2_{i}", "inventory": "china"} for i in range(4)]
            + [{"patch_id": f"usa_s2_{i}", "inventory": "usa"} for i in range(3)]
        )

    def test_ningun_inventario_aparece_en_dos_splits(self, inv):
        got = leave_inventory_out_split(inv, test_inventories=["usa"], val_inventories=["china"])
        por_split = got.groupby("split")["inventory"].apply(set)
        assert por_split["train"] & por_split["test"] == set()
        assert por_split["train"] & por_split["val"] == set()
        assert por_split["val"] & por_split["test"] == set()

    def test_asigna_todos_los_patches(self, inv):
        got = leave_inventory_out_split(inv, test_inventories=["usa"], val_inventories=["china"])
        assert len(got) == len(inv)
        assert got["split"].isin({"train", "val", "test"}).all()

    def test_los_inventarios_pedidos_van_al_split_pedido(self, inv):
        got = leave_inventory_out_split(inv, test_inventories=["usa"], val_inventories=["china"])
        assert set(got.loc[got.inventory == "usa", "split"]) == {"test"}
        assert set(got.loc[got.inventory == "china", "split"]) == {"val"}
        assert set(got.loc[got.inventory == "italy", "split"]) == {"train"}

    def test_no_muta_el_dataframe_de_entrada(self, inv):
        antes = inv.copy()
        leave_inventory_out_split(inv, test_inventories=["usa"], val_inventories=["china"])
        pd.testing.assert_frame_equal(inv, antes)

    def test_rechaza_solape_entre_test_y_val(self, inv):
        with pytest.raises(ValueError, match="solap"):
            leave_inventory_out_split(inv, test_inventories=["usa"], val_inventories=["usa"])

    def test_rechaza_inventario_inexistente(self, inv):
        with pytest.raises(ValueError, match="no existe"):
            leave_inventory_out_split(inv, test_inventories=["marte"], val_inventories=["china"])

    def test_rechaza_dejar_train_vacio(self, inv):
        with pytest.raises(ValueError, match="train"):
            leave_inventory_out_split(
                inv, test_inventories=["usa", "china"], val_inventories=["italy"]
            )
