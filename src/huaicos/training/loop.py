"""Bucle de entrenamiento y evaluación de una corrida A o B."""

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from huaicos.models.unet import UNet2D
from huaicos.training.loss import BCEDiceLoss
from huaicos.training.metrics import SegmentationMetrics, pick_best_threshold

__all__ = ["RunConfig", "RunResult", "evaluate", "train_run"]


@dataclass
class RunConfig:
    name: str
    in_channels: int
    base: int = 32
    batch_size: int = 8
    epochs: int = 40
    lr: float = 3e-4
    weight_decay: float = 1e-4
    dice_weight: float = 0.5
    pos_weight: float = 10.0
    dropout_encoder: float = 0.10
    dropout_bottleneck: float = 0.20
    grad_clip: float = 1.0
    min_epochs: int = 15
    """Piso de épocas antes de permitir early stopping, y mínimo para la época elegida.

    Sin esto, varias corridas reales seleccionaron la época 1 o 4: cuando `val` es chico
    o proviene de una sola región, su AP fluctúa lo suficiente para que el máximo caiga
    al principio y `patience` corte antes de que el modelo entrene. Guardar ese estado es
    guardar un modelo sin entrenar."""
    patience: int = 15
    """El documento técnico proponía 7. Con 340 patches de validación provenientes de
    regiones **nunca vistas**, el AP de validación fluctúa mucho entre épocas y el corte
    llegaba en la época 9 habiendo elegido la época 2: un modelo sin entrenar. Se sube a
    15, idéntico para A y para B, así que no sesga la comparación."""
    seed: int = 42
    amp: bool = True
    num_workers: int = 4


@dataclass
class RunResult:
    config: dict
    best_epoch: int
    best_val_ap: float
    threshold: float
    val_metrics: dict
    test_metrics: dict
    history: list[dict] = field(default_factory=list)
    seconds: float = 0.0

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))


def _sembrar(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


@torch.no_grad()
def evaluate(
    model: torch.nn.Module, loader: DataLoader, device: torch.device, *, amp: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve `(probabilidades, verdad)` aplanadas para todo el loader."""
    model.eval()
    probs, verdades = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast("cuda", enabled=amp and device.type == "cuda"):
            logits = model(x)
        probs.append(torch.sigmoid(logits.float()).cpu().numpy().ravel())
        verdades.append(y.numpy().astype(np.uint8).ravel())
    return np.concatenate(probs), np.concatenate(verdades)


def train_run(
    cfg: RunConfig,
    train_ds,
    val_ds,
    test_ds,
    *,
    device: torch.device,
    log_every: int = 1,
    weights_path: Path | None = None,
) -> RunResult:
    """Entrena, selecciona la mejor época por AP en validación y evalúa en test.

    El umbral de decisión se elige **en validación** maximizando F1 (§19); usar test para
    elegirlo sería optimizar sobre el conjunto de evaluación.
    """
    _sembrar(cfg.seed)
    inicio = time.time()

    modelo = UNet2D(
        in_channels=cfg.in_channels,
        base=cfg.base,
        dropout_encoder=cfg.dropout_encoder,
        dropout_bottleneck=cfg.dropout_bottleneck,
    ).to(device)

    criterio = BCEDiceLoss(dice_weight=cfg.dice_weight, pos_weight=cfg.pos_weight).to(device)
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    escalador = torch.amp.GradScaler("cuda", enabled=cfg.amp and device.type == "cuda")

    comun = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers, pin_memory=True)
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **comun)
    val_loader = DataLoader(val_ds, shuffle=False, **comun)
    test_loader = DataLoader(test_ds, shuffle=False, **comun)

    mejor_ap, mejor_epoca, mejor_estado, sin_mejora = -1.0, -1, None, 0
    historia: list[dict] = []

    for epoca in range(1, cfg.epochs + 1):
        modelo.train()
        perdida_total, n_lotes = 0.0, 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizador.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=cfg.amp and device.type == "cuda"):
                perdida = criterio(modelo(x), y)
            escalador.scale(perdida).backward()
            escalador.unscale_(optimizador)
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), cfg.grad_clip)
            escalador.step(optimizador)
            escalador.update()
            perdida_total += perdida.item()
            n_lotes += 1

        prob_val, verdad_val = evaluate(modelo, val_loader, device, amp=cfg.amp)
        metricas_val = SegmentationMetrics().update(prob_val, verdad_val).compute()
        fila = {
            "epoch": epoca,
            "train_loss": perdida_total / max(n_lotes, 1),
            "val_ap": metricas_val["ap"],
            "val_f1_at_05": metricas_val["f1"],
        }
        historia.append(fila)
        if log_every and epoca % log_every == 0:
            print(
                f"  [{cfg.name}] época {epoca:3d}  loss {fila['train_loss']:.4f}  "
                f"val AP {fila['val_ap']:.4f}  val F1@0.5 {fila['val_f1_at_05']:.4f}"
            )

        # AP para seleccionar la época: no depende del umbral, así que la selección de
        # modelo y la del umbral quedan desacopladas.
        #
        # El piso `min_epochs` se aplica a la SELECCIÓN, no sólo al corte: antes del piso
        # se guarda siempre el último estado, para no quedarse con un modelo de la época 1
        # cuando el AP de un `val` chico repica al principio.
        en_periodo_de_gracia = epoca <= cfg.min_epochs
        if en_periodo_de_gracia or metricas_val["ap"] > mejor_ap:
            mejor_ap, mejor_epoca = metricas_val["ap"], epoca
            mejor_estado = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
            sin_mejora = 0
        else:
            sin_mejora += 1
            if sin_mejora >= cfg.patience:
                print(f"  [{cfg.name}] early stopping en la época {epoca}")
                break

    if mejor_estado is not None:
        modelo.load_state_dict(mejor_estado)
        if weights_path is not None:
            torch.save(mejor_estado, weights_path)

    prob_val, verdad_val = evaluate(modelo, val_loader, device, amp=cfg.amp)
    umbral, _ = pick_best_threshold(prob_val, verdad_val, metric="f1")
    metricas_val = SegmentationMetrics().update(prob_val, verdad_val).compute(threshold=umbral)

    prob_test, verdad_test = evaluate(modelo, test_loader, device, amp=cfg.amp)
    metricas_test = SegmentationMetrics().update(prob_test, verdad_test).compute(threshold=umbral)

    return RunResult(
        config=asdict(cfg),
        best_epoch=mejor_epoca,
        best_val_ap=mejor_ap,
        threshold=umbral,
        val_metrics=metricas_val,
        test_metrics=metricas_test,
        history=historia,
        seconds=time.time() - inicio,
    )
