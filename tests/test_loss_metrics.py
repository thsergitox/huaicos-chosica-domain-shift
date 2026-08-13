import numpy as np
import pytest
import torch

from huaicos.training.loss import BCEDiceLoss, dice_loss
from huaicos.training.metrics import (
    SegmentationMetrics,
    pick_best_threshold,
    threshold_at_predicted_rate,
    trivial_f1,
)

LOGIT_ALTO, LOGIT_BAJO = 12.0, -12.0


def logits_de(mask: torch.Tensor) -> torch.Tensor:
    return torch.where(mask > 0, LOGIT_ALTO, LOGIT_BAJO)


class TestDiceLoss:
    def test_prediccion_perfecta_da_casi_cero(self):
        mask = torch.zeros(1, 1, 8, 8)
        mask[0, 0, :4, :4] = 1
        assert dice_loss(logits_de(mask), mask).item() == pytest.approx(0.0, abs=1e-3)

    def test_prediccion_invertida_da_casi_uno(self):
        mask = torch.zeros(1, 1, 8, 8)
        mask[0, 0, :4, :4] = 1
        assert dice_loss(logits_de(1 - mask), mask).item() == pytest.approx(1.0, abs=1e-2)

    def test_mascara_vacia_y_prediccion_vacia_no_dan_nan(self):
        """Con 3.8% de píxeles positivos hay patches sin positivos; un NaN acá mata
        el entrenamiento entero."""
        vacia = torch.zeros(2, 1, 8, 8)
        perdida = dice_loss(logits_de(vacia), vacia)
        assert torch.isfinite(perdida)

    def test_penaliza_predecir_todo_positivo(self):
        mask = torch.zeros(1, 1, 16, 16)
        mask[0, 0, :2, :2] = 1  # 1.5% positivos, como el dataset real
        todo = dice_loss(torch.full((1, 1, 16, 16), LOGIT_ALTO), mask)
        assert todo.item() > 0.9


class TestBCEDiceLoss:
    def test_es_la_media_ponderada_declarada(self):
        mask = torch.zeros(2, 1, 8, 8)
        mask[0, 0, :3, :3] = 1
        logits = torch.randn(2, 1, 8, 8)
        loss = BCEDiceLoss(dice_weight=0.5, pos_weight=1.0)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, mask)
        esperado = 0.5 * bce + 0.5 * dice_loss(logits, mask)
        assert loss(logits, mask).item() == pytest.approx(esperado.item(), rel=1e-5)

    def test_el_pos_weight_castiga_mas_los_falsos_negativos(self):
        """Con 3.8% de positivos, sin pos_weight la red aprende a predecir todo cero."""
        mask = torch.zeros(1, 1, 16, 16)
        mask[0, 0, :2, :2] = 1
        todo_negativo = torch.full((1, 1, 16, 16), LOGIT_BAJO)
        sin = BCEDiceLoss(pos_weight=1.0)(todo_negativo, mask)
        con = BCEDiceLoss(pos_weight=10.0)(todo_negativo, mask)
        assert con.item() > sin.item()

    def test_es_diferenciable(self):
        logits = torch.randn(1, 1, 8, 8, requires_grad=True)
        mask = torch.zeros(1, 1, 8, 8)
        mask[0, 0, :3, :3] = 1
        BCEDiceLoss()(logits, mask).backward()
        assert torch.isfinite(logits.grad).all()

    def test_dice_weight_cero_es_solo_bce(self):
        logits = torch.randn(1, 1, 8, 8)
        mask = (torch.rand(1, 1, 8, 8) > 0.7).float()
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, mask)
        assert BCEDiceLoss(dice_weight=0.0, pos_weight=1.0)(logits, mask).item() == pytest.approx(
            bce.item(), rel=1e-5
        )


class TestSegmentationMetrics:
    def test_prediccion_perfecta(self):
        mask = np.zeros((2, 8, 8), dtype=np.uint8)
        mask[0, :4, :4] = 1
        m = SegmentationMetrics()
        m.update(np.where(mask > 0, 0.99, 0.01), mask)
        got = m.compute(threshold=0.5)
        assert got["iou"] == pytest.approx(1.0)
        assert got["f1"] == pytest.approx(1.0)
        assert got["precision"] == pytest.approx(1.0)
        assert got["recall"] == pytest.approx(1.0)

    def test_valores_conocidos(self):
        """verdad=[1,1,1,0], pred=[1,1,0,1] => TP=2, FP=1, FN=1
        => P=2/3, R=2/3, F1=2/3, IoU=2/(2+1+1)=0.5"""
        verdad = np.array([[[1, 1, 1, 0]]], dtype=np.uint8)
        prob = np.array([[[0.9, 0.9, 0.1, 0.9]]])
        got = SegmentationMetrics().update(prob, verdad).compute(threshold=0.5)
        assert got["precision"] == pytest.approx(2 / 3)
        assert got["recall"] == pytest.approx(2 / 3)
        assert got["f1"] == pytest.approx(2 / 3)
        assert got["iou"] == pytest.approx(0.5)

    def test_no_reporta_accuracy_como_metrica_principal(self):
        """Con 3.8% de positivos, predecir todo cero da 96% de accuracy sin resolver
        nada. El benchmark oficial pide métricas binarias sobre la clase positiva."""
        got = SegmentationMetrics().update(np.zeros((1, 8, 8)), np.zeros((1, 8, 8), np.uint8)).compute()
        assert "accuracy" not in got
        assert {"iou", "f1", "precision", "recall", "ap"} <= set(got)

    def test_predecir_todo_negativo_da_metricas_cero(self):
        verdad = np.zeros((1, 8, 8), dtype=np.uint8)
        verdad[0, :2, :2] = 1
        got = SegmentationMetrics().update(np.zeros((1, 8, 8)), verdad).compute(threshold=0.5)
        assert got["recall"] == pytest.approx(0.0)
        assert got["iou"] == pytest.approx(0.0)
        assert got["f1"] == pytest.approx(0.0)

    def test_ap_no_depende_del_umbral(self):
        rng = np.random.default_rng(0)
        verdad = (rng.random((4, 8, 8)) > 0.8).astype(np.uint8)
        prob = rng.random((4, 8, 8))
        m = SegmentationMetrics().update(prob, verdad)
        assert m.compute(threshold=0.3)["ap"] == pytest.approx(m.compute(threshold=0.7)["ap"])

    def test_acumula_entre_lotes(self):
        rng = np.random.default_rng(1)
        verdad = (rng.random((4, 8, 8)) > 0.8).astype(np.uint8)
        prob = rng.random((4, 8, 8))
        de_una = SegmentationMetrics().update(prob, verdad).compute(threshold=0.5)
        por_lotes = SegmentationMetrics()
        por_lotes.update(prob[:2], verdad[:2]).update(prob[2:], verdad[2:])
        assert por_lotes.compute(threshold=0.5)["iou"] == pytest.approx(de_una["iou"])

    def test_falla_si_no_se_acumulo_nada(self):
        with pytest.raises(ValueError):
            SegmentationMetrics().compute()


class TestThresholdAtPredictedRate:
    """Umbral robusto a la prevalencia, para cuando no hay etiquetas con las que calibrar.

    Medido: en leave-region-out el `val` tiene 0.96 % de píxeles positivos y el `test`
    5.09 % (5.3x). Elegir el umbral maximizando F1 en ese `val` cuesta 0.0784 de F1 en
    test. En Chosica no hay etiquetas, así que el umbral tiene que salir de la
    distribución de probabilidades predichas y de la prevalencia de entrenamiento.
    """

    def test_marca_exactamente_la_fraccion_pedida(self):
        prob = np.linspace(0, 1, 1000)
        umbral = threshold_at_predicted_rate(prob, target_rate=0.10)
        assert (prob >= umbral).mean() == pytest.approx(0.10, abs=0.002)

    def test_no_usa_las_etiquetas(self):
        """La firma no acepta verdad de campo: es imposible filtrar por accidente."""
        import inspect

        assert "verdad" not in inspect.signature(threshold_at_predicted_rate).parameters
        assert "target" not in str(inspect.signature(threshold_at_predicted_rate)).split("target_rate")[0]

    def test_tasa_mas_baja_da_umbral_mas_alto(self):
        rng = np.random.default_rng(0)
        prob = rng.random(5000)
        assert threshold_at_predicted_rate(prob, target_rate=0.01) > threshold_at_predicted_rate(
            prob, target_rate=0.20
        )

    def test_funciona_con_distribucion_sesgada_a_cero(self):
        """Las probabilidades reales se apilan cerca de 0 con ~2 % de positivos."""
        rng = np.random.default_rng(1)
        prob = np.concatenate([rng.beta(1, 30, 9800), rng.beta(5, 2, 200)])
        umbral = threshold_at_predicted_rate(prob, target_rate=0.02)
        assert (prob >= umbral).mean() == pytest.approx(0.02, abs=0.003)

    def test_acepta_entrada_multidimensional(self):
        prob = np.random.default_rng(2).random((8, 128, 128))
        umbral = threshold_at_predicted_rate(prob, target_rate=0.05)
        assert (prob >= umbral).mean() == pytest.approx(0.05, abs=0.002)

    def test_rechaza_tasa_fuera_de_rango(self):
        for tasa in (0.0, 1.0, -0.1, 1.5):
            with pytest.raises(ValueError):
                threshold_at_predicted_rate(np.linspace(0, 1, 100), target_rate=tasa)

    def test_recupera_casi_todo_el_hueco_de_calibracion_medido(self):
        """Regresión del hallazgo: con un test de prevalencia 5 % y probabilidades
        informativas, fijar la tasa predicha da un F1 mucho más cercano al óptimo que
        un umbral traído de un val con prevalencia 1 %."""
        rng = np.random.default_rng(7)
        n, p = 20000, 0.05
        verdad = (rng.random(n) < p).astype(np.uint8)
        prob = np.where(verdad == 1, rng.beta(5, 3, n), rng.beta(2, 8, n))

        f1 = lambda u: SegmentationMetrics().update(prob, verdad).compute(threshold=u)["f1"]
        _, f1_optimo = pick_best_threshold(prob, verdad, metric="f1")
        f1_por_tasa = f1(threshold_at_predicted_rate(prob, target_rate=p))
        # un umbral calibrado sobre una población 5x menos densa
        f1_mal_calibrado = f1(threshold_at_predicted_rate(prob, target_rate=p / 5))

        assert f1_por_tasa > f1_mal_calibrado
        assert f1_por_tasa > 0.8 * f1_optimo


class TestPickBestThreshold:
    def test_encuentra_el_umbral_que_maximiza_f1(self):
        """El documento pide elegir el umbral en validación, no fijarlo en 0.5."""
        verdad = np.array([[[1, 1, 0, 0]]], dtype=np.uint8)
        prob = np.array([[[0.8, 0.7, 0.3, 0.2]]])
        umbral, f1 = pick_best_threshold(prob, verdad, metric="f1")
        assert 0.3 < umbral <= 0.7
        assert f1 == pytest.approx(1.0)

    def test_puede_optimizar_iou(self):
        verdad = np.array([[[1, 1, 0, 0]]], dtype=np.uint8)
        prob = np.array([[[0.8, 0.7, 0.3, 0.2]]])
        umbral, iou = pick_best_threshold(prob, verdad, metric="iou")
        assert iou == pytest.approx(1.0)

    def test_rechaza_metrica_desconocida(self):
        with pytest.raises(ValueError):
            pick_best_threshold(np.zeros((1, 2, 2)), np.zeros((1, 2, 2), np.uint8), metric="auc")


class TestTrivialF1:
    """El F1 de predecir TODOS los píxeles como positivos.

    Es la vara mínima: un modelo que no lo supera no aporta nada sobre no tener modelo.
    Sin esto, un F1 de 0.18 y uno de 0.05 parecen 'igual de malos' y son cualitativamente
    distintos — 3.10x y 0.48x la misma vara.
    """

    def test_todo_positivo_da_f1_uno(self):
        assert trivial_f1(1.0) == pytest.approx(1.0)

    def test_formula_conocida(self):
        """F1 = 2p / (1 + p): con 3.06 % de positivos da 0.0594."""
        assert trivial_f1(0.0306) == pytest.approx(0.0594, abs=1e-4)
        assert trivial_f1(0.0509) == pytest.approx(0.0969, abs=1e-4)

    def test_sin_positivos_da_cero(self):
        assert trivial_f1(0.0) == 0.0

    def test_acepta_un_arreglo_de_etiquetas(self):
        verdad = np.zeros(100, dtype=np.uint8)
        verdad[:5] = 1
        assert trivial_f1(verdad) == pytest.approx(2 * 0.05 / 1.05)

    def test_crece_con_la_prevalencia(self):
        assert trivial_f1(0.10) > trivial_f1(0.01)

    def test_rechaza_una_tasa_fuera_de_rango(self):
        with pytest.raises(ValueError, match="tasa"):
            trivial_f1(1.5)
