"""Genera una imagen adversaria (FGSM / PGD) contra ResNet-18 y la guarda como PNG.

Uso:
    uv run python lessons/perturbar_imagen.py panda.jpg
    uv run python lessons/perturbar_imagen.py panda.jpg -o salida.png --epsilon 8
    uv run python lessons/perturbar_imagen.py panda.jpg --pasos 20 --perdida margen
    uv run python lessons/perturbar_imagen.py panda.jpg --objetivo "toaster"

El PNG es obligatorio: es sin pérdida. Guardar en JPG destruye la perturbación,
porque su compresión descarta exactamente las altas frecuencias donde vive.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

MEDIA = (0.485, 0.456, 0.406)
DESVIACION = (0.229, 0.224, 0.225)
NIVEL = 1 / 255  # un nivel de intensidad de 8 bits


def elegir_dispositivo(nombre: str) -> torch.device:
    if nombre != "auto":
        return torch.device(nombre)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cargar_modelo(dispositivo: torch.device) -> tuple[torch.nn.Module, list[str]]:
    """Modelo congelado en modo evaluación: solo la entrada será variable."""
    pesos = ResNet18_Weights.DEFAULT
    modelo = resnet18(weights=pesos).to(dispositivo).eval()
    for parametro in modelo.parameters():
        parametro.requires_grad_(False)
    return modelo, pesos.meta["categories"]


def cargar_imagen(ruta: Path, lado: int | None, dispositivo: torch.device) -> torch.Tensor:
    """Devuelve un tensor [1, 3, H, W] en rango [0, 1].

    Con `lado=None` conserva la resolución original: ResNet-18 la acepta gracias
    a su AdaptiveAvgPool2d final.
    """
    imagen = Image.open(ruta).convert("RGB")
    pasos = [transforms.Resize(lado + 32, antialias=True), transforms.CenterCrop(lado)] if lado else []
    preproceso = transforms.Compose([*pasos, transforms.ToTensor()])
    return preproceso(imagen).unsqueeze(0).to(dispositivo)


def normalizar(x: torch.Tensor) -> torch.Tensor:
    media = torch.tensor(MEDIA, device=x.device).view(1, 3, 1, 1)
    desviacion = torch.tensor(DESVIACION, device=x.device).view(1, 3, 1, 1)
    return (x - media) / desviacion


def perdida_entropia(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits, y)


def perdida_margen(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Distancia a la frontera de decisión: negativa si el modelo aún acierta.

    No satura con alta confianza, a diferencia de la entropía cruzada.
    """
    correcta = logits.gather(1, y[:, None]).squeeze(1)
    mascara = F.one_hot(y, logits.size(1)).bool()
    rival = logits.masked_fill(mascara, float("-inf")).max(dim=1).values
    return (rival - correcta).mean()


PERDIDAS = {"ce": perdida_entropia, "margen": perdida_margen}


def gradiente_respecto_a_entrada(
    modelo: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    perdida: str,
) -> torch.Tensor:
    """El corazón del ataque: derivar la pérdida respecto a la IMAGEN, no a los pesos."""
    x = x.clone().detach().requires_grad_(True)
    valor = PERDIDAS[perdida](modelo(normalizar(x)), y)
    return torch.autograd.grad(valor, x)[0]


def atacar(
    modelo: torch.nn.Module,
    x0: torch.Tensor,
    y: torch.Tensor,
    epsilon: float,
    pasos: int,
    alfa: float,
    perdida: str,
    dirigido: bool,
) -> torch.Tensor:
    """Ascenso de gradiente sobre la imagen, proyectado a la bola L-infinito de radio epsilon.

    Con `pasos=1` esto es exactamente FGSM. Con más pasos, PGD.
    """
    signo = -1.0 if dirigido else 1.0
    x_adv = x0.clone().detach()

    for _ in range(pasos):
        gradiente = gradiente_respecto_a_entrada(modelo, x_adv, y, perdida)
        x_adv = x_adv + signo * alfa * gradiente.sign()
        x_adv = torch.min(torch.max(x_adv, x0 - epsilon), x0 + epsilon)
        x_adv = x_adv.clamp(0, 1)

    return x_adv.detach()


@torch.no_grad()
def predecir(modelo: torch.nn.Module, x: torch.Tensor) -> tuple[int, float]:
    probabilidades = modelo(normalizar(x)).softmax(dim=1)
    confianza, indice = probabilidades.max(dim=1)
    return indice.item(), confianza.item()


def resolver_clase(referencia: str, clases: list[str]) -> int:
    """Acepta un índice de ImageNet o parte del nombre de la clase."""
    if referencia.isdigit():
        return int(referencia)
    coincidencias = [i for i, nombre in enumerate(clases) if referencia.lower() in nombre.lower()]
    if not coincidencias:
        raise SystemExit(f"No hay ninguna clase de ImageNet que contenga '{referencia}'.")
    return coincidencias[0]


def guardar_png(x: torch.Tensor, ruta: Path) -> None:
    """Cuantiza a 8 bits y escribe. PNG es sin pérdida; JPG arruinaría el ataque."""
    octetos = (x[0] * 255).round().clamp(0, 255).to(torch.uint8).cpu()
    Image.fromarray(octetos.permute(1, 2, 0).numpy()).save(ruta)


def parsear_argumentos() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("imagen", type=Path, help="Imagen de entrada")
    parser.add_argument("-o", "--salida", type=Path, help="PNG de salida (por defecto: <imagen>_adv.png)")
    parser.add_argument("--epsilon", type=float, default=4, help="Presupuesto L-inf en niveles /255 (defecto: 4)")
    parser.add_argument("--pasos", type=int, default=1, help="1 = FGSM, >1 = PGD (defecto: 1)")
    parser.add_argument("--alfa", type=float, help="Paso por iteración en /255 (defecto: 2.5*epsilon/pasos)")
    parser.add_argument("--perdida", choices=tuple(PERDIDAS), default="ce", help="Función objetivo (defecto: ce)")
    parser.add_argument("--objetivo", help="Clase a forzar (nombre o índice). Sin esto, el ataque es no dirigido")
    parser.add_argument("--lado", type=int, default=224, help="Recorte cuadrado; 0 conserva la resolución original")
    parser.add_argument("--dispositivo", default="auto", help="auto | cpu | cuda")
    return parser.parse_args()


def main() -> None:
    args = parsear_argumentos()

    epsilon = args.epsilon * NIVEL
    alfa = (args.alfa * NIVEL) if args.alfa else (2.5 * epsilon / args.pasos)
    salida = args.salida or args.imagen.with_name(f"{args.imagen.stem}_adv.png")

    dispositivo = elegir_dispositivo(args.dispositivo)
    modelo, clases = cargar_modelo(dispositivo)
    x0 = cargar_imagen(args.imagen, args.lado or None, dispositivo)

    indice_original, confianza_original = predecir(modelo, x0)
    print(f"Original:   {clases[indice_original]}  ({100 * confianza_original:.2f}%)")

    dirigido = args.objetivo is not None
    referencia = resolver_clase(args.objetivo, clases) if dirigido else indice_original
    y = torch.tensor([referencia], device=dispositivo)
    if dirigido:
        print(f"Objetivo:   {clases[referencia]}")

    x_adv = atacar(modelo, x0, y, epsilon, args.pasos, alfa, args.perdida, dirigido)
    guardar_png(x_adv, salida)

    # Verificamos sobre el PNG ya escrito: la cuantización a 8 bits es parte del ataque.
    x_png = cargar_imagen(salida, None, dispositivo)
    indice_adv, confianza_adv = predecir(modelo, x_png)
    desviacion_real = (x_png - x0).abs().max().item() / NIVEL

    print(f"Adversaria: {clases[indice_adv]}  ({100 * confianza_adv:.2f}%)")
    print(f"Cambio máximo real: {desviacion_real:.1f}/255  ({args.pasos} paso(s), pérdida '{args.perdida}')")
    print(f"Guardada en: {salida}")

    exito = indice_adv == referencia if dirigido else indice_adv != indice_original
    print("Ataque EXITOSO" if exito else "Ataque FALLIDO — subí --epsilon o --pasos")


if __name__ == "__main__":
    main()
