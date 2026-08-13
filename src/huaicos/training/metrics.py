"""Métricas binarias sobre la clase de deslizamiento.

La tarjeta oficial del dataset recomienda explícitamente métricas **binarias** sobre la
clase positiva y no las macro-promediadas del paper. Accuracy queda deliberadamente fuera:
con ~2.4 % de píxeles positivos, predecir todo negativo da ~97.6 % de accuracy sin
resolver nada.
"""

import numpy as np
from sklearn.metrics import average_precision_score

__all__ = ["SegmentationMetrics", "pick_best_threshold", "threshold_at_predicted_rate", "trivial_f1"]

METRICAS_UMBRAL = ("iou", "f1", "precision", "recall")


def _tasas(prob: np.ndarray, verdad: np.ndarray, umbral: float) -> dict[str, float]:
    pred = prob >= umbral
    real = verdad > 0
    tp = float(np.count_nonzero(pred & real))
    fp = float(np.count_nonzero(pred & ~real))
    fn = float(np.count_nonzero(~pred & real))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    union = tp + fp + fn
    return {
        "iou": tp / union if union else 0.0,
        "f1": f1,
        "precision": precision,
        "recall": recall,
    }


class SegmentationMetrics:
    """Acumula probabilidades y etiquetas de varios lotes y calcula al final.

    Se acumula en vez de promediar métricas por lote porque IoU y F1 no son lineales:
    el promedio de IoU por lote no es el IoU del conjunto.
    """

    def __init__(self) -> None:
        self._probs: list[np.ndarray] = []
        self._verdades: list[np.ndarray] = []

    def update(self, prob: np.ndarray, verdad: np.ndarray) -> "SegmentationMetrics":
        self._probs.append(np.asarray(prob, dtype=np.float32).ravel())
        self._verdades.append(np.asarray(verdad, dtype=np.uint8).ravel())
        return self

    def _apilar(self) -> tuple[np.ndarray, np.ndarray]:
        if not self._probs:
            raise ValueError("no se acumuló ningún lote antes de calcular las métricas")
        return np.concatenate(self._probs), np.concatenate(self._verdades)

    def compute(self, *, threshold: float = 0.5) -> dict[str, float]:
        prob, verdad = self._apilar()
        salida = _tasas(prob, verdad, threshold)
        # AP resume la curva precision-recall completa: no depende del umbral.
        salida["ap"] = (
            float(average_precision_score(verdad, prob)) if verdad.any() else 0.0
        )
        salida["threshold"] = threshold
        salida["positive_rate"] = float(verdad.mean())
        return salida


def threshold_at_predicted_rate(prob: np.ndarray, *, target_rate: float) -> float:
    """Umbral tal que la fracción de píxeles marcados positivos sea `target_rate`.

    **No recibe etiquetas**, y eso es el punto: es el único criterio de umbral aplicable
    a una cuenca sin inventario de cicatrices, como Chosica.

    `target_rate` se toma de la prevalencia de **entrenamiento**, que sí se conoce.

    ## ⚠️ NO es la solución al shift de dominio — medido, no supuesto

    Se propuso para reemplazar a `pick_best_threshold` en evaluación cross-región y
    **fracasa en la mayoría de los casos**. Comparando F1 contra el baseline trivial en
    las 6 corridas (`data/results/calibration_diagnostic.csv`):

    ```
    protocolo              modelo  con umbral de val   con este criterio   óptimo
    oficial                A            3.10x               2.84x           3.12x
    oficial                B            3.24x               2.93x           3.30x
    región no vista        A            0.48x               0.37x           1.29x
    región no vista        B            1.38x               0.76x           1.39x
    región no vista + neg  A            0.45x               0.63x           2.35x
    región no vista + neg  B            0.31x               1.13x           3.11x
    ```

    Gana en 2 de 6. El motivo: sólo es correcto si `prevalencia_train ≈ prevalencia_test`,
    y al cambiar de región eso no se cumple (train 2.20 % vs test 5.09 %, 2.3x), así que
    sub-predice por ese factor y hunde el recall. Falla justo en el caso para el que se
    pensó.

    **La conclusión real:** ningún criterio de umbral escalar arregla esto, porque el
    problema es que las probabilidades no están calibradas entre dominios. Para una cuenca
    sin etiquetas, entregar **susceptibilidad relativa continua o en percentiles** y
    evaluar por ordenamiento (AP), en vez de umbralizar.

    Se conserva porque está testeada y es válida cuando las prevalencias coinciden.
    """
    if not 0.0 < target_rate < 1.0:
        raise ValueError(f"target_rate debe estar en (0, 1); recibió {target_rate}")
    p = np.asarray(prob, dtype=np.float64).ravel()
    return float(np.quantile(p, 1.0 - target_rate))


def pick_best_threshold(
    prob: np.ndarray, verdad: np.ndarray, *, metric: str = "f1", n_steps: int = 99
) -> tuple[float, float]:
    """Umbral que maximiza la métrica pedida, y su valor.

    El §19 del documento exige elegirlo en **validación** y no fijarlo en 0.5. Quien
    llame es responsable de pasar sólo datos de validación.
    """
    if metric not in METRICAS_UMBRAL:
        raise ValueError(f"métrica {metric!r} no soportada; usá una de {METRICAS_UMBRAL}")
    p = np.asarray(prob, dtype=np.float32).ravel()
    v = np.asarray(verdad, dtype=np.uint8).ravel()

    mejor_umbral, mejor_valor = 0.5, -1.0
    for umbral in np.linspace(0.01, 0.99, n_steps):
        valor = _tasas(p, v, float(umbral))[metric]
        if valor > mejor_valor:
            mejor_umbral, mejor_valor = float(umbral), valor
    return mejor_umbral, mejor_valor


def trivial_f1(positive_rate) -> float:
    """F1 de predecir que TODOS los píxeles son positivos: `2p / (1 + p)`.

    Es la vara mínima que cualquier modelo tiene que superar para aportar algo sobre no
    tener modelo. Sin ella, un F1 de 0.18 y uno de 0.05 parecen igual de malos, y son
    3.10x y 0.48x la misma vara: cualitativamente distintos.

    Acepta la tasa directamente o el arreglo de etiquetas del que sacarla.
    """
    p = float(np.asarray(positive_rate).mean())
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"la tasa de positivos debe estar en [0, 1]; recibió {p}")
    return 2 * p / (1 + p) if p else 0.0
