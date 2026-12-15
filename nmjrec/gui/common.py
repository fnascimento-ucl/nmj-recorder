"""Helpers shared by the acquisition and review windows."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from ..analysis import DetectionParams, EPPParams, StepParams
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


def step_params(rig: RigConfig) -> StepParams:
    a = rig.analysis
    return StepParams(min_step_na=a.r_min_step_na, settle_ms=a.r_settle_ms, average_ms=a.r_average_ms)


_VOLTS = {"v": 1.0, "mv": 1e-3, "uv": 1e-6, "µv": 1e-6, "μv": 1e-6}
_AMPS = {"a": 1.0, "ma": 1e-3, "ua": 1e-6, "µa": 1e-6, "μa": 1e-6, "na": 1e-9, "pa": 1e-12}


def to_mv_na(vm_units: str, im_units: str) -> tuple[float, float] | None:
    """Factors that turn the potential and current channels into mV and nA (so that mV / nA = megohms).

    None when a channel's units are not a potential or a current: a resistance then cannot be given.
    """
    v, i = _VOLTS.get(vm_units.strip().lower()), _AMPS.get(im_units.strip().lower())
    return None if v is None or i is None else (v / 1e-3, i / 1e-9)


def resistance_lines(summary: dict) -> list[str]:
    """Lines for a results box, from ``summarize_steps``."""
    if not summary.get("n"):
        return []
    n = summary["n"]
    return ["", f"Resistance: {fmt_resistance(summary['r_median_mohm'])} (median of {n} current "
                f"step{'' if n == 1 else 's'} of {summary['di_median_na']:.2f} nA; quartiles "
                f"{fmt_resistance(summary['r_q1_mohm'])} to {fmt_resistance(summary['r_q3_mohm'])})"]


def fmt_resistance(r_mohm: float) -> str:
    if r_mohm is None or not np.isfinite(r_mohm):
        return "—"
    return f"{r_mohm:.1f} MΩ" if abs(r_mohm) >= 10 else f"{r_mohm:.2f} MΩ"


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
