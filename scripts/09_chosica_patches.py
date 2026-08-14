#!/usr/bin/env python
"""Construye los patches de 128x128 de Chosica con EL MISMO preprocesamiento del train.

Cada paso replica lo que hizo `03_build_cache.py` sobre Sen12Landslides, y donde el dato
de Chosica difiere se declara explícitamente:

  bandas 10 m (B02,B03,B04,B08)   ventana entera, sin remuestrear
  bandas 20 m (B05..B12)          a 10 m con bilineal — verificado que Sen12Landslides
                                  las trae suavizadas (dup_x 0.002-0.007, igual que las
                                  de 10 m), no replicadas
  SCL                             a 10 m con vecino más cercano (dup_x 0.981 en el .nc)
  DEM                             Copernicus GLO-30 reproyectado por vecino más cercano
                                  a la grilla de 10 m: es literalmente lo que hizo el
                                  dataset (dup_x 0.600 / dup_y 0.680)
  pendiente                       slope_degrees(pixel_size_m=10, dem_posting_m=30)
  armonización                    decidida por metadato del ítem, no por fecha
  frame pre-evento                elegido con SCL por `features.frames`, no por cercanía

Uso:
  python scripts/09_chosica_patches.py [--event-date 2023-03-14] [--patches-por-lado 10]
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("AWS_NO_SIGN_REQUEST", "YES")
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "5")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "2")

import numpy as np
import pandas as pd
import rasterio
import requests
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.windows import Window, from_bounds

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from huaicos.chosica.grid import cut_patches, tile_origins
from huaicos.chosica.harmonize import harmonize_reflectance, offset_pending
from huaicos.climate.openmeteo import CLIMATE_COLUMNS, ClimateQuery, OpenMeteoClient, grid_key
from huaicos.features.frames import select_pre_event_frame, unusable_fraction
from huaicos.features.indices import ndmi, ndvi
from huaicos.features.tensor import DEM_POSTING_M, PIXEL_SIZE_M, SPATIAL_CHANNELS
from huaicos.features.terrain import slope_degrees

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ / "data" / "derived" / "chosica"

STAC = "https://earth-search.aws.element84.com/v1/search"
TILE = "MGRS-18LUM"  # cubre Chosica entera; mezclar tiles metería bordes de swath

# Centro de Lurigancho-Chosica. El AOI se ancla acá y se extiende en la grilla nativa
# de Sentinel-2, sin remuestrear las bandas de 10 m.
CENTRO_LON, CENTRO_LAT = -76.6969, -11.9403

# Nombre del asset en Earth Search -> banda de Sen12Landslides, con su resolución nativa.
BANDAS_ASSET = {
    "B02": ("blue", 10),
    "B03": ("green", 10),
    "B04": ("red", 10),
    "B05": ("rededge1", 20),
    "B06": ("rededge2", 20),
    "B07": ("rededge3", 20),
    "B08": ("nir", 10),
    "B8A": ("nir08", 20),
    "B11": ("swir16", 20),
    "B12": ("swir22", 20),
}

# Sen12Landslides trae 15 pasos temporales por patch, aproximadamente un año.
MESES_CANDIDATOS = 12
MAX_CANDIDATOS = 20


def buscar_items(*, event_date: str, bbox: list[float]) -> list[dict]:
    """Ítems S2 L2A del tile, estrictamente anteriores al evento."""
    inicio = (np.datetime64(event_date, "D") - np.timedelta64(MESES_CANDIDATOS * 30, "D")).astype(str)
    consulta = {
        "collections": ["sentinel-2-l2a"],
        "bbox": bbox,
        "datetime": f"{inicio}T00:00:00Z/{event_date}T00:00:00Z",
        "limit": 200,
    }
    r = requests.post(STAC, json=consulta, timeout=120)
    r.raise_for_status()
    items = [f for f in r.json()["features"] if f["properties"].get("grid:code") == TILE]
    items.sort(key=lambda f: f["properties"]["datetime"])
    return items[-MAX_CANDIDATOS:]


def ventana_aoi(href_10m: str, *, lado_px: int) -> tuple[Window, rasterio.Affine, str]:
    """Ventana de `lado_px` píxeles centrada en Chosica, alineada a la grilla nativa."""
    with rasterio.open(href_10m) as ds:
        t = Transformer.from_crs("EPSG:4326", ds.crs, always_xy=True)
        este, norte = t.transform(CENTRO_LON, CENTRO_LAT)
        fila, col = ds.index(este, norte)
        ventana = Window(col - lado_px // 2, fila - lado_px // 2, lado_px, lado_px)
        if ventana.col_off < 0 or ventana.row_off < 0:
            raise SystemExit("el AOI se sale del tile por el norte/oeste")
        if ventana.col_off + lado_px > ds.width or ventana.row_off + lado_px > ds.height:
            raise SystemExit("el AOI se sale del tile por el sur/este")
        return ventana, ds.window_transform(ventana), str(ds.crs)


def leer_banda(item: dict, asset: str, *, bounds, lado_px: int, remuestreo) -> np.ndarray:
    """Lee la ventana del AOI y la lleva a `lado_px` x `lado_px`."""
    with rasterio.open(item["assets"][asset]["href"]) as ds:
        w = from_bounds(*bounds, ds.transform)
        return ds.read(
            1, window=w, out_shape=(lado_px, lado_px), resampling=remuestreo, boundless=False
        )


def dem_copernicus(*, bounds, crs: str, transform, lado_px: int) -> np.ndarray:
    """Copernicus GLO-30 reproyectado a la grilla de 10 m por VECINO MÁS CERCANO.

    Es la reproducción exacta de lo que hay en los `.nc`: WorldDEM-30 replicado. Usar
    bilineal acá suavizaría el escalón de 3 px y la pendiente saldría de otro dominio
    que el que vio la red.
    """
    t = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    esquinas = [t.transform(x, y) for x, y in [(bounds[0], bounds[1]), (bounds[2], bounds[3])]]
    lons, lats = zip(*esquinas)
    margen = 0.02
    bbox = [min(lons) - margen, min(lats) - margen, max(lons) + margen, max(lats) + margen]

    r = requests.post(
        STAC, json={"collections": ["cop-dem-glo-30"], "bbox": bbox, "limit": 20}, timeout=120
    )
    r.raise_for_status()
    items = r.json()["features"]
    if not items:
        raise SystemExit("Copernicus GLO-30 no devolvió tiles para el AOI")

    destino = np.full((lado_px, lado_px), np.nan, dtype=np.float32)
    for item in items:
        with rasterio.open(item["assets"]["data"]["href"]) as ds:
            trozo = np.full((lado_px, lado_px), np.nan, dtype=np.float32)
            reproject(
                source=rasterio.band(ds, 1),
                destination=trozo,
                dst_transform=transform,
                dst_crs=crs,
                dst_nodata=np.nan,
                resampling=Resampling.nearest,
            )
        destino = np.where(np.isnan(destino), trozo, destino)
    return destino


def clima_por_patch(centros: pd.DataFrame, *, event_date: str) -> pd.DataFrame:
    """Las seis features climáticas por patch, deduplicando por celda de ERA5."""
    cliente = OpenMeteoClient()
    centros = centros.copy()
    centros["celda"] = [
        grid_key(lat, lon, resolution=0.25) for lat, lon in zip(centros["lat"], centros["lon"])
    ]
    cache: dict[str, dict[str, float]] = {}
    for celda in sorted(centros["celda"].unique()):
        lat_txt, lon_txt = celda.split("_")
        cache[celda] = cliente.fetch(
            ClimateQuery(
                key=(celda, event_date),
                lat=float(lat_txt),
                lon=float(lon_txt),
                event_date=event_date,
            )
        )
    print(f"  celdas ERA5 consultadas: {len(cache)} para {len(centros)} patches", flush=True)
    return pd.DataFrame([cache[c] for c in centros["celda"]], index=centros.index)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--event-date",
        default="2023-03-14",
        help="fecha de referencia; corte del clima a su medianoche (ciclón Yaku)",
    )
    ap.add_argument("--patches-por-lado", type=int, default=10)
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=SALIDA,
        help="directorio de salida; permite conservar una versión por fecha",
    )
    args = ap.parse_args()

    salida = args.output_dir
    lado_px = args.patches_por_lado * 128
    salida.mkdir(parents=True, exist_ok=True)
    print(f"AOI: {lado_px}x{lado_px} px = {lado_px * PIXEL_SIZE_M / 1000:.1f} km de lado")
    print(f"fecha de referencia: {args.event_date}")

    bbox_busqueda = [CENTRO_LON - 0.15, CENTRO_LAT - 0.15, CENTRO_LON + 0.15, CENTRO_LAT + 0.15]
    items = buscar_items(event_date=args.event_date, bbox=bbox_busqueda)
    if not items:
        raise SystemExit("sin ítems Sentinel-2 anteriores al evento")
    print(f"candidatos pre-evento: {len(items)} "
          f"({items[0]['properties']['datetime'][:10]} .. {items[-1]['properties']['datetime'][:10]})")

    _, transform, crs = ventana_aoi(items[-1]["assets"]["red"]["href"], lado_px=lado_px)
    bounds = (
        transform.c,
        transform.f - lado_px * PIXEL_SIZE_M,
        transform.c + lado_px * PIXEL_SIZE_M,
        transform.f,
    )
    print(f"CRS {crs} | bounds {tuple(round(b, 1) for b in bounds)}")

    # --- selección del frame pre-evento con SCL, igual que en entrenamiento -----------
    print("leyendo SCL de los candidatos...", flush=True)
    scl = np.stack(
        [
            leer_banda(it, "scl", bounds=bounds, lado_px=lado_px, remuestreo=Resampling.nearest)
            for it in items
        ]
    )
    elegido, frac = select_pre_event_frame(scl, pre_index=len(items) - 1)
    item = items[elegido]
    fecha = item["properties"]["datetime"][:10]
    print(f"frame elegido: {item['id']} ({fecha}) | fracción inservible en el AOI {frac:.4f}")
    for i, it in enumerate(items):
        marca = "  <--" if i == elegido else ""
        print(f"    {it['properties']['datetime'][:10]}  inservible={unusable_fraction(scl[i]):.4f}{marca}")

    # --- bandas espectrales ----------------------------------------------------------
    props = item["properties"]
    restar = offset_pending(
        offset_applied=props.get("earthsearch:boa_offset_applied"),
        processing_baseline=props.get("s2:processing_baseline"),
    )
    print(f"baseline {props.get('s2:processing_baseline')} | "
          f"boa_offset_applied={props.get('earthsearch:boa_offset_applied')} | "
          f"restar 1000 DN: {restar}")

    bandas = {}
    for banda, (asset, res_m) in BANDAS_ASSET.items():
        crudo = leer_banda(
            item,
            asset,
            bounds=bounds,
            lado_px=lado_px,
            remuestreo=Resampling.nearest if res_m == 10 else Resampling.bilinear,
        )
        bandas[banda] = harmonize_reflectance(crudo, subtract_offset=restar)
        print(f"  {banda} ({res_m} m) mediana {np.median(bandas[banda]):7.1f}", flush=True)

    # --- DEM y pendiente -------------------------------------------------------------
    print("descargando Copernicus GLO-30...", flush=True)
    dem = dem_copernicus(bounds=bounds, crs=crs, transform=transform, lado_px=lado_px)
    sin_dato = int(np.isnan(dem).sum())
    if sin_dato:
        print(f"  ojo: {sin_dato} píxeles sin DEM; se rellenan con la mediana")
        dem = np.where(np.isnan(dem), np.nanmedian(dem), dem)
    pendiente = slope_degrees(dem, pixel_size_m=PIXEL_SIZE_M, dem_posting_m=DEM_POSTING_M)
    print(f"  DEM {dem.min():.0f}-{dem.max():.0f} m | pendiente media {pendiente.mean():.2f}°"
          f" máx {pendiente.max():.2f}°")

    canales = {
        **bandas,
        "DEM": dem.astype(np.float32),
        "slope": pendiente,
        "NDVI": ndvi(b08=bandas["B08"], b04=bandas["B04"]),
        "NDMI": ndmi(b08=bandas["B08"], b11=bandas["B11"]),
    }
    lienzo = np.stack([canales[c] for c in SPATIAL_CHANNELS]).astype(np.float32)

    # --- corte en patches ------------------------------------------------------------
    origenes = tile_origins(height_px=lado_px, width_px=lado_px, patch_px=128)
    patches = cut_patches(lienzo, origenes, patch_px=128)
    scl_patches = cut_patches(scl[elegido][None], origenes, patch_px=128)[:, 0]
    nubes = np.array([unusable_fraction(p) for p in scl_patches], dtype=np.float32)
    print(f"patches: {patches.shape} | nubosidad máx por patch {nubes.max():.4f}")

    # --- metadatos y clima -----------------------------------------------------------
    a_wgs = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    centros = []
    for (f, c) in origenes:
        este = transform.c + (c + 64) * PIXEL_SIZE_M
        norte = transform.f - (f + 64) * PIXEL_SIZE_M
        lon, lat = a_wgs.transform(este, norte)
        centros.append({"row": f, "col": c, "este": este, "norte": norte, "lon": lon, "lat": lat})
    meta = pd.DataFrame(centros)
    meta["cloud_frac"] = nubes

    print("consultando clima en Open-Meteo...", flush=True)
    meta = pd.concat([meta, clima_por_patch(meta, event_date=args.event_date)], axis=1)
    print(meta[list(CLIMATE_COLUMNS)].describe().loc[["mean", "min", "max"]].to_string())

    np.save(salida / "patches_spatial.npy", patches.astype(np.float32))
    np.save(salida / "aoi_spatial.npy", lienzo)
    np.save(salida / "aoi_scl.npy", scl[elegido])
    meta.to_csv(salida / "patches_index.csv", index=False)
    (salida / "aoi_meta.json").write_text(
        json.dumps(
            {
                "event_date": args.event_date,
                "item_id": item["id"],
                "item_datetime": props["datetime"],
                "processing_baseline": props.get("s2:processing_baseline"),
                "boa_offset_applied": props.get("earthsearch:boa_offset_applied"),
                "boa_offset_subtracted_by_us": bool(restar),
                "unusable_fraction_aoi": float(frac),
                "crs": crs,
                "transform": list(transform)[:6],
                "bounds": list(bounds),
                "lado_px": lado_px,
                "pixel_size_m": PIXEL_SIZE_M,
                "dem_source": "Copernicus GLO-30 (earth-search cop-dem-glo-30), vecino más cercano",
                "dem_posting_m": DEM_POSTING_M,
                "spatial_channels": list(SPATIAL_CHANNELS),
                "candidatos": [
                    {"id": it["id"], "fecha": it["properties"]["datetime"][:10],
                     "inservible": float(unusable_fraction(scl[i]))}
                    for i, it in enumerate(items)
                ],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    print(f"\nescrito en {salida}")


if __name__ == "__main__":
    main()
