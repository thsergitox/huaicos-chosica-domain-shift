"""Función de pérdida para segmentación con clase positiva rara.

`Loss = (1 - w) * BCE ponderada + w * Dice`, con `w = 0.5` por defecto (§14 del documento
técnico). Con ~2.4 % de píxeles positivos, la BCE sola converge a predecir todo negativo;
el término Dice penaliza directamente la falta de solapamiento.
"""

import torch
from torch import nn
from torch.nn import functional as F

__all__ = ["BCEDiceLoss", "dice_loss"]

EPS = 1e-6


def dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """1 - Dice sobre el lote completo.

    El epsilon en numerador y denominador hace que máscara vacía con predicción vacía dé
    0 en vez de NaN: hay patches sin píxeles positivos y un NaN mata el entrenamiento.
    """
    prob = torch.sigmoid(logits)
    interseccion = (prob * target).sum()
    suma = prob.sum() + target.sum()
    return 1.0 - (2.0 * interseccion + EPS) / (suma + EPS)


class BCEDiceLoss(nn.Module):
    def __init__(self, *, dice_weight: float = 0.5, pos_weight: float = 1.0) -> None:
        super().__init__()
        if not 0.0 <= dice_weight <= 1.0:
            raise ValueError(f"dice_weight debe estar en [0, 1]; recibió {dice_weight}")
        self.dice_weight = dice_weight
        self.register_buffer("pos_weight", torch.tensor(float(pos_weight)))

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(
            logits, target, pos_weight=self.pos_weight.to(logits.device)
        )
        if self.dice_weight == 0.0:
            return bce
        return (1.0 - self.dice_weight) * bce + self.dice_weight * dice_loss(logits, target)
