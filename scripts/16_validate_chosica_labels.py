#!/usr/bin/env python
"""Valida un manifest local antes de incorporarlo al entrenamiento.

Uso:
  python scripts/16_validate_chosica_labels.py data/chosica/manifest.csv \
      --mask-root data/chosica
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from huaicos.chosica.labels import validate_label_manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--mask-root", type=Path, default=None)
    args = parser.parse_args()

    report = validate_label_manifest(
        pd.read_csv(args.manifest), mask_root=args.mask_root, check_masks=True
    )
    for warning in report.warnings:
        print(f"WARNING: {warning}")
    for error in report.errors:
        print(f"ERROR: {error}")
    if report.ok:
        print(f"OK: {len(pd.read_csv(args.manifest))} filas válidas")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
