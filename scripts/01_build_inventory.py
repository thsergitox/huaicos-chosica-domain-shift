#!/usr/bin/env python
"""Escanea los .nc, construye el inventario y valida la semántica de `pre_post_dates`.

Salidas:
  data/derived/inventory.csv        una fila por patch, con lon/lat WGS84 y pre_index
  data/derived/pre_post_report.txt  resultado de la validación empírica
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from huaicos.dataset.inventory import build_inventory, verify_pre_post_semantics
from huaicos.dataset.splits import (
    leave_inventory_out_split,
    load_official_split,
    pick_holdout_inventories,
)

RAIZ = Path(__file__).resolve().parents[1]
PATCHES = RAIZ / "data" / "sen12ls" / "patches_s2"
REFERENCIA = RAIZ / "data" / "reference"
SALIDA = RAIZ / "data" / "derived"


def main() -> None:
    SALIDA.mkdir(parents=True, exist_ok=True)

    oficiales = load_official_split(REFERENCIA / "splits.json")
    print(f"split oficial S12LS-LD: {len(oficiales)} patches")

    print(f"escaneando {PATCHES} ...")
    inv = build_inventory(PATCHES, official_splits=oficiales, workers=8)
    print(f"inventario: {len(inv)} patches")

    # --- validación empírica de pre_post_dates -------------------------------
    reporte = verify_pre_post_semantics(inv)
    lineas = [
        "VALIDACIÓN: pre_post_dates son índices, no conteos",
        f"patches anotados con event_date: {reporte['n_anotados']}",
        f"declared_pre == índice recalculado: {reporte['coinciden']}",
        f"tasa de coincidencia: {reporte['tasa']:.4%}",
        f"discrepancias: {len(reporte['discrepancias'])}",
    ]
    for patch_id, declarado, correcto in reporte["discrepancias"][:20]:
        lineas.append(f"  {patch_id}: declarado={declarado} recalculado={correcto}")
    if len(reporte["discrepancias"]) > 20:
        lineas.append(f"  ... y {len(reporte['discrepancias']) - 20} más")

    # --- protocolo leave-inventory-out ---------------------------------------
    ld = inv[inv["official_split"].notna()]
    test_inv, val_inv = pick_holdout_inventories(ld, test_frac=0.15, val_frac=0.10)
    lio = leave_inventory_out_split(inv, test_inventories=test_inv, val_inventories=val_inv)
    inv["lio_split"] = lio["split"]

    lineas += [
        "",
        "PROTOCOLO leave-inventory-out (regiones enteras fuera del train)",
        f"test: {sorted(test_inv)}",
        f"val:  {sorted(val_inv)}",
    ]
    for split, sub in inv.groupby("lio_split"):
        anotados = int(sub["annotated"].sum())
        lineas.append(
            f"  {split:6s} {len(sub):6d} patches | anotados {anotados:5d} "
            f"| negativos {len(sub) - anotados:5d}"
        )

    # --- resumen general -----------------------------------------------------
    lineas += [
        "",
        "RESUMEN DEL INVENTARIO",
        f"total patches: {len(inv)}",
        f"anotados: {int(inv['annotated'].sum())} "
        f"({inv['annotated'].mean():.1%})",
        f"máscara estática en todos: {bool(inv['mask_is_static'].all())}",
        f"con pre_index resuelto: {int(inv['pre_index'].notna().sum())}",
        f"inventarios: {inv['inventory'].nunique()}",
        f"rango lon: [{inv.lon.min():.3f}, {inv.lon.max():.3f}]",
        f"rango lat: [{inv.lat.min():.3f}, {inv.lat.max():.3f}]",
        f"n_times distintos: {sorted(inv['n_times'].unique())}",
    ]

    texto = "\n".join(lineas)
    print("\n" + texto)
    (SALIDA / "pre_post_report.txt").write_text(texto + "\n")
    inv.to_csv(SALIDA / "inventory.csv", index=False)
    print(f"\nescrito {SALIDA / 'inventory.csv'}")


if __name__ == "__main__":
    main()
