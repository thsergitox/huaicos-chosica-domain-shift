"""U-Net 2D para segmentación píxel a píxel.

Arquitectura del §12 del documento técnico: encoder de 4 bloques, bottleneck, decoder
simétrico con skip connections. Ronneberger et al. (2015), https://arxiv.org/abs/1505.04597

La ablación A vs B cambia **sólo** `in_channels` (14 vs 20). Todo lo demás es idéntico,
así que la diferencia de parámetros entre A y B es exactamente la primera convolución:
sin eso, una mejora de B podría venir de tener más capacidad, no del clima.
"""

import torch
from torch import nn

__all__ = ["UNet2D"]

PROFUNDIDAD = 4  # número de downsamplings; obliga a lados divisibles por 2**4


class BloqueDoble(nn.Module):
    """Conv 3x3 -> BN -> ReLU, dos veces."""

    def __init__(self, entrada: int, salida: int, dropout: float = 0.0) -> None:
        super().__init__()
        capas = [
            nn.Conv2d(entrada, salida, 3, padding=1, bias=False),
            nn.BatchNorm2d(salida),
            nn.ReLU(inplace=True),
            nn.Conv2d(salida, salida, 3, padding=1, bias=False),
            nn.BatchNorm2d(salida),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            capas.append(nn.Dropout2d(dropout))
        self.bloque = nn.Sequential(*capas)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bloque(x)


class UNet2D(nn.Module):
    def __init__(
        self,
        *,
        in_channels: int,
        base: int = 32,
        dropout_encoder: float = 0.10,
        dropout_bottleneck: float = 0.20,
    ) -> None:
        super().__init__()
        anchos = [base * 2**i for i in range(PROFUNDIDAD)]  # 32, 64, 128, 256

        self.encoder = nn.ModuleList()
        entrada = in_channels
        for ancho in anchos:
            self.encoder.append(BloqueDoble(entrada, ancho, dropout_encoder))
            entrada = ancho

        self.pool = nn.MaxPool2d(2)
        self.bottleneck = BloqueDoble(anchos[-1], anchos[-1] * 2, dropout_bottleneck)

        self.upsamples = nn.ModuleList()
        self.decoder = nn.ModuleList()
        entrada = anchos[-1] * 2
        for ancho in reversed(anchos):
            self.upsamples.append(nn.ConvTranspose2d(entrada, ancho, 2, stride=2))
            self.decoder.append(BloqueDoble(ancho * 2, ancho, dropout_encoder))
            entrada = ancho

        self.head = nn.Conv2d(anchos[0], 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Devuelve **logits** `(N, 1, H, W)`.

        Sin sigmoide: la loss usa `BCEWithLogits`, que lo aplica internamente de forma
        numéricamente estable. Aplicarlo también acá daría un doble sigmoide silencioso.
        """
        multiplo = 2**PROFUNDIDAD
        alto, ancho = x.shape[-2:]
        if alto % multiplo or ancho % multiplo:
            raise ValueError(
                f"el lado debe ser divisible por {multiplo}; recibió {alto}x{ancho}. "
                "Con otro tamaño las skip connections no coinciden."
            )

        saltos = []
        for bloque in self.encoder:
            x = bloque(x)
            saltos.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)

        for subir, bloque, salto in zip(self.upsamples, self.decoder, reversed(saltos)):
            x = bloque(torch.cat([subir(x), salto], dim=1))

        return self.head(x)
