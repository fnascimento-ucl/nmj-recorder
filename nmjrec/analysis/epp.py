"""Measurement of evoked endplate potentials and quantal content.

Conventions (the ones usual in the NMJ literature):

* every EPP is measured from a local baseline taken just before its stimulus,
  so amplitudes in a train are not inflated by the tail of the previous EPP;
* EPPs are corrected for non-linear summation (McLachlan & Martin 1981,
  J Physiol 311:307):  EPP' = EPP / (1 - f * EPP / E),  E = |Vm - Erev|, f = 0.8;
* EPP' and MEPP amplitudes are normalised to a standard resting potential
  (default -75 mV) by the ratio of driving forces;
* quantal content (direct method) m = mean EPP' / mean MEPP.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .events import _cross_back, driving_force_scale, lowpass


@dataclass
class EPPParams:
    baseline_ms: float = 2.0  # local baseline window ending just before the stimulus
    blank_ms: float = 0.6  # stimulus artefact: interpolated over, not searched
    search_ms: float = 12.0  # peak search window after the stimulus
    lowpass_hz: float = 2000.0
    min_amp: float = 0.0  # smaller responses are flagged as failures


@dataclass
class EPPTable:
    """One row per stimulus (and per sweep when built from many sweeps)."""

    sweep: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    pulse: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    stim_s: np.ndarray = field(default_factory=lambda: np.zeros(0))
    rmp: np.ndarray = field(default_factory=lambda: np.zeros(0))  # resting potential of the sweep
    baseline: np.ndarray = field(default_factory=lambda: np.zeros(0))  # just before the stimulus
    amplitude: np.ndarray = field(default_factory=lambda: np.zeros(0))
    latency_ms: np.ndarray = field(default_factory=lambda: np.zeros(0))  # stimulus to 10 % of peak
    rise_ms: np.ndarray = field(default_factory=lambda: np.zeros(0))  # 10-90 %
    decay_ms: np.ndarray = field(default_factory=lambda: np.zeros(0))
    peak_s: np.ndarray = field(default_factory=lambda: np.zeros(0))
    failure: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))

    COLUMNS = ("sweep", "pulse", "stim_s", "rmp", "baseline", "amplitude", "latency_ms", "rise_ms", "decay_ms",
               "peak_s", "failure")

    def __len__(self) -> int:
        return len(self.stim_s)

    def columns(self) -> dict[str, np.ndarray]:
        return {k: getattr(self, k) for k in self.COLUMNS}

    @classmethod
    def concat(cls, tables: list["EPPTable"]) -> "EPPTable":
        if not tables:
            return cls()
        return cls(**{k: np.concatenate([getattr(t, k) for t in tables]) for k in cls.COLUMNS})

    def of_pulse(self, pulse: int) -> "EPPTable":
        keep = self.pulse == pulse
        return EPPTable(**{k: getattr(self, k)[keep] for k in self.COLUMNS})


def blank_artifacts(x: np.ndarray, fs: float, stim_s: np.ndarray, blank_ms: float) -> np.ndarray:
    """Replace each stimulus artefact by a straight line so filtering cannot smear it."""
    y = np.array(x, dtype=float)
    nb = max(1, int(round(blank_ms * 1e-3 * fs)))
    for t in np.asarray(stim_s):
        a = int(round(t * fs)) - 1
        b = a + nb + 1
        if a < 1 or b >= len(y) - 1:
            continue
        y[a:b] = np.linspace(y[a - 1], y[b], b - a + 2)[1:-1]
    return y


def sweep_rmp(x: np.ndarray, fs: float, first_stim_s: float | None) -> float:
    """Resting potential: median of the trace before the first stimulus (or of the whole trace)."""
    if first_stim_s is None or first_stim_s * fs < 20:
        return float(np.median(x))
    return float(np.median(x[:int(first_stim_s * fs) - 2]))


def measure_epps(x: np.ndarray, fs: float, stim_s: np.ndarray, prm: EPPParams | None = None,
                 sweep: int = 0) -> EPPTable:
    """Measure the response to every stimulus in one trace (sweep or continuous segment)."""
    prm = prm or EPPParams()
    stim_s = np.sort(np.asarray(stim_s, dtype=float))
    if len(stim_s) == 0:
        return EPPTable()
    xf = lowpass(blank_artifacts(x, fs, stim_s, prm.blank_ms), fs, prm.lowpass_hz)
    rmp = sweep_rmp(xf, fs, float(stim_s[0]))
    gap = max(1, int(round(0.0002 * fs)))
    bl_n = max(2, int(round(prm.baseline_ms * 1e-3 * fs)))
    blank_n = max(1, int(round(prm.blank_ms * 1e-3 * fs)))
    rows = []
    for k, t in enumerate(stim_s):
        i = int(round(t * fs))
        a0, a1 = i - gap - bl_n, i - gap
        s0 = i + blank_n
        nxt = int(round(stim_s[k + 1] * fs)) - gap if k + 1 < len(stim_s) else len(xf)
        s1 = min(i + int(round(prm.search_ms * 1e-3 * fs)), nxt, len(xf))
        if a0 < 0 or s1 - s0 < 3:
            rows.append((sweep, k, t, rmp, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, True))
            continue
        base = float(xf[a0:a1].mean())
        ipk = s0 + int(np.argmax(xf[s0:s1]))
        amp = float(xf[ipk] - base)
        latency = rise = decay = np.nan
        failure = not amp > prm.min_amp
        if amp > 0:
            rising = xf[i:ipk + 1] - base
            t10, t90 = _cross_back(rising, 0.1 * amp), _cross_back(rising, 0.9 * amp)
            latency, rise = t10 / fs * 1e3, (t90 - t10) / fs * 1e3
            falling = xf[ipk:min(nxt, len(xf))] - base
            end = np.flatnonzero(falling < 0.2 * amp)
            stop = end[0] if len(end) else len(falling)
            start = np.flatnonzero(falling <= 0.9 * amp)
            start = start[0] if len(start) else 0
            if stop - start >= 4 and np.all(falling[start:stop] > 0):
                slope = np.polyfit(np.arange(start, stop) / fs, np.log(falling[start:stop]), 1)[0]
                if slope < 0:
                    decay = -1e3 / slope
        rows.append((sweep, k, t, rmp, base, amp, latency, rise, decay, ipk / fs, failure))
    a = np.array(rows, dtype=float)
    return EPPTable(sweep=a[:, 0].astype(int), pulse=a[:, 1].astype(int), stim_s=a[:, 2], rmp=a[:, 3],
                    baseline=a[:, 4], amplitude=a[:, 5], latency_ms=a[:, 6], rise_ms=a[:, 7], decay_ms=a[:, 8],
                    peak_s=a[:, 9], failure=a[:, 10].astype(bool))


# ---- corrections -----------------------------------------------------------
def correct_nls(epp, vm, reversal: float = 0.0, f: float = 0.8):
    """McLachlan & Martin correction for non-linear summation. NaN where it is not defined."""
    epp = np.asarray(epp, dtype=float)
    drive = np.abs(np.asarray(vm, dtype=float) - reversal)
    denom = 1.0 - f * epp / drive
    return np.where(denom > 0.05, epp / np.where(denom > 0.05, denom, 1.0), np.nan)


def normalize_amplitude(amp, vm, standard: float = -75.0, reversal: float = 0.0):
    """Scale an amplitude recorded at ``vm`` to the standard potential by the ratio of driving forces.

    NaN where ``vm`` is too close to the reversal potential, or beyond it (see ``driving_force_scale``).
    """
    return np.asarray(amp, dtype=float) * driving_force_scale(vm, standard, reversal)


def quantal_content_direct(epp_amp, epp_vm, mepp_amp_norm: float, standard: float = -75.0, reversal: float = 0.0,
                           f: float = 0.8) -> dict:
    """Direct method: mean corrected, normalised EPP divided by mean normalised MEPP.

    ``epp_vm`` is the membrane potential just before each EPP. ``mepp_amp_norm``
    must already be normalised to the same standard potential.
    """
    corrected = normalize_amplitude(correct_nls(epp_amp, epp_vm, reversal, f), epp_vm, standard, reversal)
    ok = np.isfinite(corrected)
    mean = float(np.mean(corrected[ok])) if ok.any() else float("nan")
    usable = mepp_amp_norm is not None and np.isfinite(mepp_amp_norm) and mepp_amp_norm > 0
    return dict(n=int(ok.sum()), epp_raw_mean=float(np.nanmean(epp_amp)) if np.size(epp_amp) else float("nan"),
                epp_corrected_mean=mean,
                epp_corrected_sd=float(np.std(corrected[ok], ddof=1)) if ok.sum() > 1 else float("nan"),
                mepp_amp=float(mepp_amp_norm) if usable else float("nan"),
                quantal_content=mean / mepp_amp_norm if usable else float("nan"), corrected=corrected)


def quantal_content_failures(n_trials: int, n_failures: int) -> float:
    """Method of failures (Poisson release, low quantal content): m = ln(N / N0)."""
    if n_failures <= 0 or n_trials <= 0:
        return float("nan")
    return float(np.log(n_trials / n_failures))
