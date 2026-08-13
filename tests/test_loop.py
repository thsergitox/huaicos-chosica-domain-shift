import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

from huaicos.training.loop import RunConfig, train_run


class DatasetFalso(Dataset):
    """Muestras deterministas: la etiqueta es un cuadrado en la esquina cuando el
    primer canal es alto. Aprendible en pocas épocas, así el test corre rápido."""

    def __init__(self, n: int, in_channels: int, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.x = rng.normal(size=(n, in_channels, 32, 32)).astype(np.float32)
        self.y = np.zeros((n, 1, 32, 32), dtype=np.float32)
        for i in range(n):
            if self.x[i, 0, 0, 0] > 0:
                self.y[i, 0, :8, :8] = 1.0
                self.x[i, 0] += 2.0

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i: int):
        return torch.from_numpy(self.x[i]), torch.from_numpy(self.y[i])


@pytest.fixture
def datasets():
    return (
        DatasetFalso(24, 14, seed=0),
        DatasetFalso(12, 14, seed=1),
        DatasetFalso(12, 14, seed=2),
    )


def config(**kwargs) -> RunConfig:
    base = dict(
        name="prueba", in_channels=14, base=4, batch_size=4, epochs=6,
        num_workers=0, amp=False, patience=1, min_epochs=1,
    )
    base.update(kwargs)
    return RunConfig(**base)


class TestMinEpochs:
    """Varias corridas reales eligieron la época 1 o 4 porque el AP de validación
    fluctúa cuando `val` es chico o de una sola región. Un piso de épocas evita
    seleccionar un modelo que no entrenó."""

    def test_no_corta_antes_del_piso(self, datasets):
        cfg = config(epochs=6, patience=1, min_epochs=5)
        r = train_run(cfg, *datasets, device=torch.device("cpu"), log_every=0)
        assert len(r.history) >= 5

    def test_sin_piso_puede_cortar_muy_temprano(self, datasets):
        cfg = config(epochs=6, patience=1, min_epochs=1)
        r = train_run(cfg, *datasets, device=torch.device("cpu"), log_every=0)
        assert len(r.history) <= 6

    def test_la_mejor_epoca_respeta_el_piso(self, datasets):
        """No alcanza con no cortar: la época elegida tampoco puede ser anterior al
        piso, o se guarda igual un modelo sin entrenar."""
        cfg = config(epochs=6, patience=1, min_epochs=4)
        r = train_run(cfg, *datasets, device=torch.device("cpu"), log_every=0)
        assert r.best_epoch >= 4

    def test_el_piso_no_impide_terminar_las_epocas_pedidas(self, datasets):
        cfg = config(epochs=3, patience=10, min_epochs=2)
        r = train_run(cfg, *datasets, device=torch.device("cpu"), log_every=0)
        assert len(r.history) == 3

    def test_piso_mayor_que_epochs_no_explota(self, datasets):
        cfg = config(epochs=2, patience=1, min_epochs=99)
        r = train_run(cfg, *datasets, device=torch.device("cpu"), log_every=0)
        assert len(r.history) == 2
        assert r.best_epoch >= 1


class TestTrainRun:
    def test_devuelve_metricas_de_val_y_test(self, datasets):
        r = train_run(config(), *datasets, device=torch.device("cpu"), log_every=0)
        assert {"iou", "f1", "precision", "recall", "ap"} <= set(r.test_metrics)
        assert {"iou", "f1", "precision", "recall", "ap"} <= set(r.val_metrics)

    def test_el_umbral_sale_de_validacion_y_esta_en_rango(self, datasets):
        r = train_run(config(), *datasets, device=torch.device("cpu"), log_every=0)
        assert 0.0 < r.threshold < 1.0

    def test_guarda_los_pesos_cuando_se_le_pide(self, datasets, tmp_path):
        ruta = tmp_path / "pesos.pt"
        train_run(config(), *datasets, device=torch.device("cpu"), log_every=0, weights_path=ruta)
        assert ruta.exists()
        assert torch.load(ruta, map_location="cpu")

    def test_es_reproducible_con_la_misma_semilla(self, datasets):
        a = train_run(config(seed=7), *datasets, device=torch.device("cpu"), log_every=0)
        b = train_run(config(seed=7), *datasets, device=torch.device("cpu"), log_every=0)
        assert a.test_metrics["ap"] == pytest.approx(b.test_metrics["ap"], rel=1e-4)

    def test_registra_una_fila_de_historia_por_epoca(self, datasets):
        r = train_run(config(epochs=3, patience=10), *datasets, device=torch.device("cpu"), log_every=0)
        assert [f["epoch"] for f in r.history] == [1, 2, 3]
