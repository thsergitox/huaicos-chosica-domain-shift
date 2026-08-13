#!/usr/bin/env python
"""Inferencia sobre Chosica con los pesos ya entrenados, y el mapa con su caveat.

El caveat no es retórico, está medido en `10_chosica_domain_shift.py`: Chosica se corre
1.07 sigma medianos respecto del train, contra 0.16-0.53 de las cuatro regiones no vistas
donde el F1 ya cae a 0.48x el baseline trivial. Este mapa se produce igual, pero como
**salida de un modelo fuera de dominio**, no como producto de susceptibilidad.

No hay inventario local de cicatrices, así que no hay métrica. El contraste contra
GEOCATMIN es descriptivo y se declara como tal: son puntos de peligro **reportado**,
sesgados hacia quebradas pobladas, con coordenada aproximada. No son una máscara de
verdad de campo.

Uso:
  python scripts/12_chosica_inference.py
"""

import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from huaicos.dataset.cache_dataset import NormStats
from huaicos.features.tensor import CLIMATE_CHANNELS, SPATIAL_CHANNELS
from huaicos.models.unet import UNet2D

RAIZ = Path(__file__).resolve().parents[1]
CHOSICA = RAIZ / "data" / "derived" / "chosica"
RESULTADOS = RAIZ / "data" / "results"
FIGURAS = RAIZ / "docs" / "figuras"
GEOCATMIN = RAIZ / "notebooks" / "zipfolder"

CORRIDAS = [
    ("lio", "A_sin_clima", False),
    ("lio", "B_con_clima", True),
    ("official", "A_sin_clima", False),
    ("official", "B_con_clima", True),
]
# El mapa que se muestra sale del protocolo leave-inventory-out: Chosica es región no
# vista, así que el split oficial no es la referencia honesta.
PRINCIPAL = ("lio", "B_con_clima")

RADIO_MUESTREO = 2  # +-2 celdas de 10 m: la coordenada de GEOCATMIN es aproximada


def entrada(patches: np.ndarray, clima: np.ndarray, norm: NormStats, *, usa_clima: bool):
    """Replica exactamente lo que arma `HuaicoDataset.__getitem__`."""
    x = (patches - norm.spatial_mean[None, :, None, None]) / norm.spatial_std[None, :, None, None]
    if usa_clima:
        z = (clima - norm.climate_mean[None]) / norm.climate_std[None]
        canales = np.broadcast_to(z[:, :, None, None], (*z.shape, *patches.shape[2:]))
        x = np.concatenate([x, canales], axis=1)
    return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))


@torch.no_grad()
def predecir(pesos: Path, x: torch.Tensor, *, device) -> np.ndarray:
    modelo = UNet2D(in_channels=x.shape[1]).to(device)
    modelo.load_state_dict(torch.load(pesos, map_location=device))
    modelo.eval()
    salida = []
    for i in range(0, len(x), 8):
        salida.append(torch.sigmoid(modelo(x[i : i + 8].to(device)).float()).cpu().numpy())
    return np.concatenate(salida)[:, 0]


def ensamblar(probs: np.ndarray, meta: pd.DataFrame, lado_px: int) -> np.ndarray:
    mapa = np.full((lado_px, lado_px), np.nan, dtype=np.float32)
    for p, (_, fila) in zip(probs, meta.iterrows()):
        f, c = int(fila["row"]), int(fila["col"])
        mapa[f : f + 128, c : c + 128] = p
    return mapa


def puntos_geocatmin(aoi: dict) -> gpd.GeoDataFrame:
    """Peligros reportados por INGEMMET dentro del AOI, reproyectados a la grilla."""
    capas = []
    for archivo, etiqueta in [
        ("Peligros_Geologicos.shp", "peligro"),
        ("Zonas_Criticas.shp", "zona_critica"),
    ]:
        g = gpd.read_file(GEOCATMIN / archivo).to_crs(aoi["crs"])
        g["fuente"] = etiqueta
        tipo = "TIPO_PELIG" if "TIPO_PELIG" in g.columns else "PELIGROS_G"
        capas.append(g[["geometry", "fuente", tipo]].rename(columns={tipo: "tipo"}))
    todo = pd.concat(capas, ignore_index=True)
    oeste, sur, este, norte = aoi["bounds"]
    dentro = todo.cx[oeste:este, sur:norte].copy()
    dentro["col"] = ((dentro.geometry.x - oeste) / aoi["pixel_size_m"]).astype(int)
    dentro["fila"] = ((norte - dentro.geometry.y) / aoi["pixel_size_m"]).astype(int)
    return dentro


def contraste(mapa: np.ndarray, puntos: gpd.GeoDataFrame) -> dict:
    """Probabilidad máxima en el entorno de cada punto reportado, contra el fondo del AOI.

    Descriptivo, no una métrica: los puntos marcan peligro **reportado** donde hay gente,
    no todas las laderas inestables, y su coordenada es aproximada.
    """
    valores = []
    for _, p in puntos.iterrows():
        f, c = int(p["fila"]), int(p["col"])
        trozo = mapa[
            max(f - RADIO_MUESTREO, 0) : f + RADIO_MUESTREO + 1,
            max(c - RADIO_MUESTREO, 0) : c + RADIO_MUESTREO + 1,
        ]
        if trozo.size:
            valores.append(float(np.nanmax(trozo)))
    v = np.array(valores)
    fondo = mapa[np.isfinite(mapa)]
    return {
        "n_puntos": len(v),
        "prob_mediana_en_puntos": float(np.median(v)),
        "prob_mediana_fondo": float(np.median(fondo)),
        "percentil_del_punto_mediano": float((fondo < np.median(v)).mean() * 100),
    }


def main() -> None:
    aoi = json.loads((CHOSICA / "aoi_meta.json").read_text())
    lado_px = aoi["lado_px"]
    patches = np.load(CHOSICA / "patches_spatial.npy")
    meta = pd.read_csv(CHOSICA / "patches_index.csv")
    clima = meta[list(CLIMATE_CHANNELS)].to_numpy(dtype=np.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device} | {len(patches)} patches | imagen {aoi['item_datetime'][:10]}")

    umbrales = (
        pd.read_csv(RESULTADOS / "ablation_summary.csv")
        .set_index(["protocolo", "modelo"])["umbral"]
        .to_dict()
    )
    puntos = puntos_geocatmin(aoi)
    print(f"GEOCATMIN dentro del AOI: {len(puntos)} puntos "
          f"({puntos['fuente'].value_counts().to_dict()})")

    mapas, resumen = {}, []
    for protocolo, etiqueta, usa_clima in CORRIDAS:
        pesos = RESULTADOS / f"best_{protocolo}_{etiqueta}.pt"
        if not pesos.exists():
            print(f"  falta {pesos.name}: se omite")
            continue
        norm = NormStats.load(RESULTADOS / f"norm_{protocolo}.json")
        x = entrada(patches, clima, norm, usa_clima=usa_clima)
        mapa = ensamblar(predecir(pesos, x, device=device), meta, lado_px)
        mapas[(protocolo, etiqueta)] = mapa

        umbral = umbrales.get((protocolo, etiqueta), 0.5)
        marcado = float(np.nanmean(mapa > umbral))
        fila = {
            "protocolo": protocolo,
            "modelo": etiqueta,
            "umbral_de_val": umbral,
            "prob_media": float(np.nanmean(mapa)),
            "prob_p50": float(np.nanpercentile(mapa, 50)),
            "prob_p99": float(np.nanpercentile(mapa, 99)),
            "frac_area_marcada": marcado,
            **contraste(mapa, puntos),
        }
        resumen.append(fila)
        print(f"  {protocolo:9s} {etiqueta:12s} umbral {umbral:.2f} | "
              f"prob media {fila['prob_media']:.4f} p99 {fila['prob_p99']:.4f} | "
              f"área marcada {marcado * 100:6.2f} % | "
              f"puntos GEOCATMIN en el percentil {fila['percentil_del_punto_mediano']:.0f}")

    tabla = pd.DataFrame(resumen)
    tabla.to_csv(RESULTADOS / "chosica_inferencia.csv", index=False)

    claves = list(mapas)
    if len(claves) > 1:
        print("\ncorrelación entre mapas (Pearson sobre los 1.64 M píxeles):")
        for i, a in enumerate(claves):
            for b in claves[i + 1 :]:
                r = np.corrcoef(mapas[a].ravel(), mapas[b].ravel())[0, 1]
                print(f"  {a[0]}/{a[1]:12s} vs {b[0]}/{b[1]:12s}  r = {r:+.3f}")

    np.savez_compressed(
        CHOSICA / "mapas_probabilidad.npz",
        **{f"{p}__{m}": v for (p, m), v in mapas.items()},
    )
    _figuras(aoi, mapas, puntos, umbrales)
    print(f"\nescrito en {RESULTADOS / 'chosica_inferencia.csv'} y {CHOSICA / 'mapas_probabilidad.npz'}")


def _figuras(aoi, mapas, puntos, umbrales) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURAS.mkdir(parents=True, exist_ok=True)
    lienzo = np.load(CHOSICA / "aoi_spatial.npy")
    rgb = np.stack([lienzo[SPATIAL_CHANNELS.index(b)] for b in ("B04", "B03", "B02")], axis=-1)
    rgb = np.clip((rgb - np.percentile(rgb, 2)) / (np.percentile(rgb, 98) - np.percentile(rgb, 2)), 0, 1)

    clave = PRINCIPAL if PRINCIPAL in mapas else next(iter(mapas))
    mapa = mapas[clave]
    umbral = umbrales.get(clave, 0.5)

    fig, ejes = plt.subplots(1, 3, figsize=(18, 7.2))
    ejes[0].imshow(rgb)
    ejes[0].set_title(f"Sentinel-2 RGB — {aoi['item_datetime'][:10]}", fontsize=11)

    ejes[1].imshow(lienzo[SPATIAL_CHANNELS.index("slope")], cmap="magma", vmin=0, vmax=60)
    ejes[1].set_title("Pendiente — Copernicus GLO-30, posting 30 m", fontsize=11)

    im = ejes[2].imshow(mapa, cmap="inferno", vmin=0, vmax=1)
    ejes[2].scatter(puntos["col"], puntos["fila"], s=7, c="cyan", alpha=0.8, linewidths=0)
    ejes[2].set_title(
        f"Probabilidad — {clave[0]}/{clave[1]}, umbral {umbral:.2f}\n"
        "cian: peligros reportados por GEOCATMIN (no es verdad de campo)",
        fontsize=11,
    )
    fig.colorbar(im, ax=ejes[2], fraction=0.046)
    for e in ejes:
        e.set_xticks([])
        e.set_yticks([])
    fig.suptitle(
        "Chosica, 12.8 x 12.8 km — SALIDA FUERA DE DOMINIO: los 14 canales se corren 1.07 sigma "
        "medianos respecto del train,\ncontra 0.16-0.53 de las regiones no vistas donde el F1 ya "
        "cae a 0.48x el baseline trivial. No es un mapa de susceptibilidad validado.",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(FIGURAS / "chosica_mapa.png", dpi=150)
    print(f"  figura: {FIGURAS / 'chosica_mapa.png'}")

    shift = pd.read_csv(RESULTADOS / "chosica_domain_shift.csv")
    regiones = pd.read_csv(RESULTADOS / "chosica_region_shift.csv")
    fig2, (a, b) = plt.subplots(1, 2, figsize=(15, 5.4))
    orden = shift.sort_values("shift_sigma")
    a.barh(orden["channel"], orden["shift_sigma"],
           color=["#c0392b" if abs(v) > 1 else "#7f8c8d" for v in orden["shift_sigma"]])
    a.axvline(0, color="k", lw=0.8)
    for x in (-1, 1):
        a.axvline(x, color="k", lw=0.6, ls=":")
    a.set_xlabel("corrimiento respecto de train (sigmas de train)")
    a.set_title("Chosica canal por canal\nrojo = más de 1 sigma fuera")

    colores = ["#c0392b" if r == "CHOSICA" else "#2980b9" for r in regiones["region"]]
    b.bar(regiones["region"], regiones["shift_mediano"], color=colores)
    b.set_ylabel("|corrimiento| mediano (sigmas)")
    b.set_title("Chosica contra las 4 regiones no vistas\ndonde el F1 ya cae a 0.48x el baseline")
    b.tick_params(axis="x", rotation=20)
    fig2.tight_layout()
    fig2.savefig(FIGURAS / "chosica_shift_dominio.png", dpi=150)
    print(f"  figura: {FIGURAS / 'chosica_shift_dominio.png'}")


if __name__ == "__main__":
    main()
