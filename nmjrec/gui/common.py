"""Helpers shared by the acquisition and review windows."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from ..analysis import DetectionParams, EPPParams
from ..config import RigConfig


def detection_params(rig: RigConfig, threshold: float | None = None) -> DetectionParams:
    a = rig.analysis
    return DetectionParams(rise_ms=a.mepp_rise_ms, decay_ms=a.mepp_decay_ms,
                           threshold=a.mepp_threshold if threshold is None else threshold,
                           min_amp=a.mepp_min_amp_mv, max_amp=a.mepp_max_amp_mv, lowpass_hz=a.lowpass_hz)


def epp_params(rig: RigConfig) -> EPPParams:
    a = rig.analysis
    return EPPParams(baseline_ms=a.epp_baseline_ms, blank_ms=a.epp_blank_ms, search_ms=a.epp_search_ms,
                     lowpass_hz=a.lowpass_hz)


def write_csv(path: Path | str, columns: dict[str, np.ndarray]) -> None:
    names = list(columns)
    rows = zip(*(np.asarray(columns[k]).tolist() for k in names))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(names)
        w.writerows(rows)


def fmt(value: float, digits: int = 2, unit: str = "") -> str:
    """Number for a read-out; an em dash when there is nothing to show."""
    if value is None or not np.isfinite(value):
        return "—"
    return f"{value:.{digits}f}{(' ' + unit) if unit else ''}"
