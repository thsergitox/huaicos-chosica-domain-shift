import numpy as np
import pandas as pd

from huaicos.chosica.labels import validate_label_manifest


def manifest(**overrides):
    row = {
        "patch_id": "p1",
        "event_id": "e1",
        "event_date": "2023-03-14",
        "pre_image_id": "pre",
        "pre_image_date": "2022-12-06",
        "post_image_id": "post",
        "post_image_date": "2023-03-21",
        "mask_path": "p1.npy",
        "label_status": "positive",
        "label_source": "manual",
        "label_version": "v1",
        "annotator": "a",
        "confidence": 0.9,
        "split": "train",
        "crs": "EPSG:32718",
        "resolution_m": 10,
        "width_px": 128,
        "height_px": 128,
    }
    row.update(overrides)
    return pd.DataFrame([row])


def test_manifesto_valido_y_mascara_positiva(tmp_path):
    mask = np.zeros((128, 128), dtype=np.uint8)
    mask[1:3, 1:3] = 1
    np.save(tmp_path / "p1.npy", mask)
    report = validate_label_manifest(manifest(), mask_root=tmp_path)
    assert report.ok, report.errors


def test_rechaza_pre_evento_que_mira_el_futuro(tmp_path):
    np.save(tmp_path / "p1.npy", np.zeros((128, 128), dtype=np.uint8))
    report = validate_label_manifest(
        manifest(pre_image_date="2023-03-15", label_status="negative"), mask_root=tmp_path
    )
    assert any("pre_image_date" in error for error in report.errors)


def test_rechaza_fuga_de_evento_entre_splits(tmp_path):
    np.save(tmp_path / "p1.npy", np.ones((128, 128), dtype=np.uint8))
    frame = pd.concat([manifest(), manifest(patch_id="p2", split="test")], ignore_index=True)
    report = validate_label_manifest(frame, mask_root=tmp_path)
    assert any("fuga" in error for error in report.errors)


def test_rechaza_mascara_no_binaria(tmp_path):
    np.save(tmp_path / "p1.npy", np.full((128, 128), 2, dtype=np.uint8))
    report = validate_label_manifest(manifest(), mask_root=tmp_path)
    assert any("binaria" in error for error in report.errors)
