"""Validación de inventarios de etiquetas locales para Chosica.

El manifest es deliberadamente explícito: la imagen pre-evento es la entrada del
modelo; la imagen post-evento sólo justifica la máscara. Las particiones se validan
por evento para impedir fuga espacial/temporal entre train, validation y test.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

LABEL_COLUMNS = (
    "patch_id",
    "event_id",
    "event_date",
    "pre_image_id",
    "pre_image_date",
    "post_image_id",
    "post_image_date",
    "mask_path",
    "label_status",
    "label_source",
    "label_version",
    "annotator",
    "confidence",
    "split",
    "crs",
    "resolution_m",
    "width_px",
    "height_px",
)

CLIMATE_LABEL_COLUMNS = (
    "patch_id",
    "event_date",
    "rain24",
    "rain72",
    "rain7d",
    "rain_max_1h",
    "soil_moisture_0_7",
    "soil_moisture_7_28",
    "climate_source",
    "climate_cell_id",
)

_STATUSES = {"positive", "negative", "uncertain"}
_SPLITS = {"train", "val", "test", "unassigned"}


@dataclass
class ValidationReport:
    """Resultado serializable de una validación de manifest."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _missing_columns(frame: pd.DataFrame, required: tuple[str, ...]) -> list[str]:
    return [column for column in required if column not in frame.columns]


def _date_column(frame: pd.DataFrame, name: str, report: ValidationReport) -> pd.Series:
    values = pd.to_datetime(frame[name], errors="coerce", utc=True)
    if values.isna().any():
        rows = list(np.flatnonzero(values.isna())[:5])
        report.errors.append(f"{name}: fechas inválidas o vacías en filas {rows}")
    return values


def validate_label_manifest(
    frame: pd.DataFrame,
    *,
    mask_root: str | Path | None = None,
    check_masks: bool = True,
) -> ValidationReport:
    """Valida estructura, cronología, máscaras y partición de etiquetas Chosica.

    ``mask_path`` debe apuntar a un ``.npy`` binario de forma ``(128, 128)``. La
    validación no permite que un mismo ``event_id`` aparezca en más de un split.
    """

    report = ValidationReport()
    missing = _missing_columns(frame, LABEL_COLUMNS)
    if missing:
        report.errors.append(f"faltan columnas obligatorias: {', '.join(missing)}")
        return report
    if frame.empty:
        report.errors.append("el manifest no contiene filas")
        return report

    for column in ("patch_id", "event_id", "pre_image_id", "post_image_id", "mask_path", "label_source", "label_version", "annotator", "split", "crs"):
        if frame[column].isna().any() or frame[column].astype(str).str.strip().eq("").any():
            report.errors.append(f"{column}: contiene valores vacíos")

    duplicated = frame.loc[frame["patch_id"].duplicated(keep=False), "patch_id"].unique()
    if len(duplicated):
        report.errors.append(f"patch_id duplicados: {list(duplicated[:5])}")

    invalid_status = set(frame["label_status"].astype(str)) - _STATUSES
    if invalid_status:
        report.errors.append(f"label_status desconocido: {sorted(invalid_status)}")
    invalid_split = set(frame["split"].astype(str)) - _SPLITS
    if invalid_split:
        report.errors.append(f"split desconocido: {sorted(invalid_split)}")

    event_splits = frame[frame["split"] != "unassigned"].groupby("event_id")["split"].nunique()
    leaked = event_splits[event_splits > 1].index.tolist()
    if leaked:
        report.errors.append(f"event_id presente en varios splits (fuga): {leaked[:5]}")

    event_date = _date_column(frame, "event_date", report)
    pre_date = _date_column(frame, "pre_image_date", report)
    post_date = _date_column(frame, "post_image_date", report)
    valid_dates = event_date.notna() & pre_date.notna() & post_date.notna()
    if ((pre_date >= event_date) & valid_dates).any():
        report.errors.append("hay entradas con pre_image_date >= event_date")
    if ((post_date < event_date) & valid_dates).any():
        report.errors.append("hay entradas con post_image_date < event_date")

    numeric = ("confidence", "resolution_m", "width_px", "height_px")
    for column in numeric:
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any():
            report.errors.append(f"{column}: contiene valores no numéricos")
    confidence = pd.to_numeric(frame["confidence"], errors="coerce")
    if ((confidence < 0) | (confidence > 1)).any():
        report.errors.append("confidence debe estar en [0, 1]")
    if (pd.to_numeric(frame["resolution_m"], errors="coerce") != 10).any():
        report.errors.append("resolution_m debe ser 10 para compatibilidad con la U-Net")
    if (pd.to_numeric(frame["width_px"], errors="coerce") != 128).any() or (pd.to_numeric(frame["height_px"], errors="coerce") != 128).any():
        report.errors.append("width_px y height_px deben ser 128")

    if check_masks:
        root = Path(mask_root) if mask_root is not None else Path(".")
        for row in frame.itertuples(index=False):
            path = root / str(row.mask_path)
            if not path.exists():
                report.errors.append(f"máscara inexistente: {path}")
                continue
            try:
                mask = np.load(path)
            except Exception as exc:  # pragma: no cover - el mensaje depende del backend
                report.errors.append(f"máscara ilegible {path}: {exc}")
                continue
            if mask.shape != (128, 128):
                report.errors.append(f"máscara {path}: forma {mask.shape}, se esperaba (128, 128)")
            if not set(np.unique(mask)).issubset({0, 1}):
                report.errors.append(f"máscara {path}: debe ser binaria 0/1")
            positivos = bool(np.asarray(mask).sum())
            if row.label_status == "positive" and not positivos:
                report.errors.append(f"{row.patch_id}: positive pero máscara vacía")
            if row.label_status == "negative" and positivos:
                report.errors.append(f"{row.patch_id}: negative pero máscara no vacía")

    if (frame["label_status"] == "uncertain").any() and (frame["split"] != "unassigned").any():
        report.warnings.append("las etiquetas uncertain no deben entrar a train/val/test")
    if (frame["split"] == "unassigned").any():
        report.warnings.append("hay filas unassigned; no se usarán para entrenar ni evaluar")
    return report


def validate_climate_table(frame: pd.DataFrame) -> ValidationReport:
    """Valida la tabla climática que acompaña al manifest local."""

    report = ValidationReport()
    missing = _missing_columns(frame, CLIMATE_LABEL_COLUMNS)
    if missing:
        report.errors.append(f"faltan columnas climáticas: {', '.join(missing)}")
        return report
    for column in CLIMATE_LABEL_COLUMNS[2:8]:
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any() or not np.isfinite(values).all():
            report.errors.append(f"{column}: contiene NaN/inf o valores no numéricos")
    if frame["patch_id"].duplicated().any():
        report.errors.append("patch_id duplicados en la tabla climática")
    return report
