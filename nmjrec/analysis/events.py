"""Detection and measurement of spontaneous events (MEPPs).

Detection is the sliding scaled-template method of Clements & Bekkers (1997,
Biophys J 73:220): at every sample a bi-exponential template is scaled and
offset to fit the data, and an event is declared where the fitted amplitude
exceeds ``threshold`` times the standard error of the fit. Each event is then
measured on the low-pass filtered trace against its own local baseline.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import signal

from ..waveforms import biexp_kernel


@dataclass
class DetectionParams:
    rise_ms: float = 0.5  # template time constants
    decay_ms: float = 3.0
    threshold: float = 4.0  # fitted amplitude / standard error
    min_amp: float = 0.2  # accepted amplitude range, signal units (mV)
    max_amp: float = 5.0
    lowpass_hz: float = 2000.0
    baseline_ms: float = 2.0  # local baseline window before each event
    peak_window_ms: float = 5.0  # peak searched this long after the onset
    min_interval_ms: float = 2.0  # closer detections are merged
    max_rise_ms: float = 3.0  # slower 10-90 % rise times are rejected
    polarity: int = 1  # +1 depolarising events, -1 hyperpolarising


@dataclass
class Events:
    """Detected events; all arrays have one entry per event."""

    onset_s: np.ndarray = field(default_factory=lambda: np.zeros(0))
    peak_s: np.ndarray = field(default_factory=lambda: np.zeros(0))
    amplitude: np.ndarray = field(default_factory=lambda: np.zeros(0))
    baseline: np.ndarray = field(default_factory=lambda: np.zeros(0))
    rise_ms: np.ndarray = field(default_factory=lambda: np.zeros(0))  # 10-90 %
    decay_ms: np.ndarray = field(default_factory=lambda: np.zeros(0))  # exponential time constant
    halfwidth_ms: np.ndarray = field(default_factory=lambda: np.zeros(0))
    score: np.ndarray = field(default_factory=lambda: np.zeros(0))
    analysed_s: float = 0.0  # duration searched (stimulus windows excluded)

    COLUMNS = ("onset_s", "peak_s", "amplitude", "baseline", "rise_ms", "decay_ms", "halfwidth_ms", "score")

    def __len__(self) -> int:
        return len(self.onset_s)

    @property
    def frequency_hz(self) -> float:
        return len(self) / self.analysed_s if self.analysed_s > 0 else float("nan")

    def columns(self) -> dict[str, np.ndarray]:
        return {k: getattr(self, k) for k in self.COLUMNS}

    def select(self, keep: np.ndarray) -> "Events":
        return Events(**{k: getattr(self, k)[keep] for k in self.COLUMNS}, analysed_s=self.analysed_s)


def lowpass(x: np.ndarray, fs: float, cutoff_hz: float) -> np.ndarray:
    """Zero-phase 4-pole Butterworth low-pass; returns ``x`` if the cut-off is not below Nyquist."""
    if not cutoff_hz or cutoff_hz >= 0.45 * fs or len(x) < 30:
        return np.asarray(x, dtype=float)
    sos = signal.butter(4, cutoff_hz, btype="low", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def template_match(x: np.ndarray, template: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Clements-Bekkers detection criterion and fitted scale for every window start."""
    x = np.asarray(x, dtype=float)
    p = np.asarray(template, dtype=float)
    n = len(p)
    if len(x) < n + 1:
        return np.zeros(0), np.zeros(0)
    x = x - np.median(x)  # keeps the running sums small and accurate
    c1 = np.concatenate(([0.0], np.cumsum(x)))
    c2 = np.concatenate(([0.0], np.cumsum(x * x)))
    sum_y = c1[n:] - c1[:-n]
    sum_y2 = c2[n:] - c2[:-n]
    sum_py = signal.correlate(x, p, mode="valid", method="fft")
    sp, sp2 = p.sum(), (p * p).sum()
    scale = (sum_py - sp * sum_y / n) / (sp2 - sp * sp / n)
    offset = (sum_y - scale * sp) / n
    sse = sum_y2 + scale ** 2 * sp2 + n * offset ** 2 - 2.0 * (scale * sum_py + offset * sum_y - scale * offset * sp)
    se = np.sqrt(np.maximum(sse, 1e-30) / (n - 1))
    return scale / se, scale


def _cross_back(seg: np.ndarray, level: float) -> float:
    """Fractional index of the last upward crossing of ``level`` before the end of ``seg``."""
    below = np.flatnonzero(seg < level)
    if len(below) == 0 or below[-1] + 1 >= len(seg):
        return float("nan")
    j = below[-1]
    return j + (level - seg[j]) / (seg[j + 1] - seg[j])


def _cross_forward(seg: np.ndarray, level: float) -> float:
    """Fractional index of the first downward crossing of ``level`` in ``seg``."""
    below = np.flatnonzero(seg < level)
    if len(below) == 0 or below[0] == 0:
        return float("nan")
    j = below[0]
    return j - 1 + (seg[j - 1] - level) / (seg[j - 1] - seg[j])


def measure_event(xf: np.ndarray, fs: float, i_on: int, i_limit: int, prm: DetectionParams) -> dict | None:
    """Measure one event whose onset is near ``i_on`` on the filtered trace ``xf``."""
    gap = max(1, int(round(0.0002 * fs)))
    bl_n = max(2, int(round(prm.baseline_ms * 1e-3 * fs)))
    a0, a1 = i_on - gap - bl_n, i_on - gap
    if a0 < 0:
        return None
    base = float(xf[a0:a1].mean())
    pk_end = min(i_on + int(round(prm.peak_window_ms * 1e-3 * fs)), len(xf), i_limit)
    if pk_end - i_on < 3:
        return None
    ipk = i_on + int(np.argmax(xf[i_on:pk_end]))
    amp = float(xf[ipk] - base)
    if amp <= 0:
        return None
    rising = xf[a1:ipk + 1] - base
    t10, t90 = _cross_back(rising, 0.1 * amp), _cross_back(rising, 0.9 * amp)
    rise_ms = (t90 - t10) / fs * 1e3
    dec_end = min(ipk + int(round(6.0 * prm.decay_ms * 1e-3 * fs)), len(xf), max(i_limit, ipk + 2))
    falling = xf[ipk:dec_end] - base
    t50r, t50f = _cross_back(rising, 0.5 * amp), _cross_forward(falling, 0.5 * amp)
    half_ms = ((ipk - a1 - t50r) + t50f) / fs * 1e3
    decay_ms = float("nan")
    end = np.flatnonzero(falling < 0.2 * amp)
    stop = end[0] if len(end) else len(falling)
    start = np.flatnonzero(falling <= 0.9 * amp)
    start = start[0] if len(start) else 0
    if stop - start >= 4 and np.all(falling[start:stop] > 0):
        slope = np.polyfit(np.arange(start, stop) / fs, np.log(falling[start:stop]), 1)[0]
        if slope < 0:
            decay_ms = -1e3 / slope
    return dict(peak_i=ipk, amplitude=amp, baseline=base, rise_ms=rise_ms, decay_ms=decay_ms, halfwidth_ms=half_ms)


TEMPLATE_DECAYS = 5.0  # length of the detection template after the onset, in decay time constants


def excluded_mask(n: int, fs: float, exclude, prm: DetectionParams, lead: bool = True) -> np.ndarray:
    """Samples at which an event may not start, for windows given in seconds.

    With ``lead``, each window also covers the stretch before it in which an
    event cannot be detected, because the template fitted to it would reach
    into the window (a stimulus artefact or a current pulse there spoils the
    fit). Counting that stretch as searched would make the frequency read low.
    """
    mask = np.zeros(n, dtype=bool)
    before = int(round(max(TEMPLATE_DECAYS * prm.decay_ms, prm.peak_window_ms) * 1e-3 * fs)) if lead else 0
    for a, b in exclude or []:
        mask[max(0, int(a * fs) - before):max(0, int(np.ceil(b * fs)))] = True
    return mask


def detect_events(x: np.ndarray, fs: float, prm: DetectionParams | None = None,
                  exclude: list[tuple[float, float]] | None = None, t0: float = 0.0) -> Events:
    """Detect and measure events in a continuous trace.

    ``exclude`` lists time windows (s, relative to the start of ``x``) that are
    not searched, e.g. around nerve stimuli and current pulses; no measurement
    reads into them either (an event shortly before one keeps its amplitude,
    and its decay is fitted only up to the window). ``t0`` is added to
    reported times.
    """
    prm = prm or DetectionParams()
    x = np.asarray(x, dtype=float) * (1 if prm.polarity >= 0 else -1)
    n = len(x)
    excluded = excluded_mask(n, fs, exclude, prm)
    analysed_s = float((~excluded).sum()) / fs
    # for every sample, the start of the next window: measurements stop there
    inside = excluded_mask(n, fs, exclude, prm, lead=False)
    wall = np.minimum.accumulate(np.where(inside, np.arange(n), n)[::-1])[::-1] if inside.any() else None

    pre = max(2, int(round(0.001 * fs)))  # flat lead-in so the fit locks onto the onset
    template = np.concatenate((np.zeros(pre), biexp_kernel(fs, prm.rise_ms, prm.decay_ms,
                                                           TEMPLATE_DECAYS * prm.decay_ms)))
    crit, _ = template_match(x, template)
    if len(crit) == 0:
        return Events(analysed_s=analysed_s)
    above = crit >= prm.threshold
    edges = np.diff(above.astype(np.int8))
    starts = np.flatnonzero(edges == 1) + 1
    ends = np.flatnonzero(edges == -1) + 1
    if above[0]:
        starts = np.concatenate(([0], starts))
    if above[-1]:
        ends = np.concatenate((ends, [len(above)]))

    onsets, scores = [], []
    min_gap = int(round(prm.min_interval_ms * 1e-3 * fs))
    for s, e in zip(starts, ends):
        i = s + int(np.argmax(crit[s:e]))
        on = i + pre
        if excluded[min(on, n - 1)]:
            continue
        if onsets and on - onsets[-1] < min_gap:
            if crit[i] > scores[-1]:
                onsets[-1], scores[-1] = on, float(crit[i])
            continue
        onsets.append(on)
        scores.append(float(crit[i]))

    xf = lowpass(x, fs, prm.lowpass_hz)
    rows = []
    for k, on in enumerate(onsets):
        limit = onsets[k + 1] if k + 1 < len(onsets) else n
        if wall is not None:
            limit = min(limit, int(wall[on]))
        m = measure_event(xf, fs, on, limit, prm)
        if m is None:
            continue
        if not (prm.min_amp <= m["amplitude"] <= prm.max_amp):
            continue
        if not np.isfinite(m["rise_ms"]) or m["rise_ms"] > prm.max_rise_ms:
            continue
        rows.append((t0 + on / fs, t0 + m["peak_i"] / fs, m["amplitude"], m["baseline"] * (1 if prm.polarity >= 0 else -1),
                     m["rise_ms"], m["decay_ms"], m["halfwidth_ms"], scores[k]))
    if not rows:
        return Events(analysed_s=analysed_s)
    a = np.array(rows, dtype=float)
    return Events(*(a[:, i] for i in range(a.shape[1])), analysed_s=analysed_s)


def average_event(x: np.ndarray, fs: float, onset_s: np.ndarray, pre_ms: float = 2.0, post_ms: float = 20.0,
                  t0: float = 0.0, exclude: list[tuple[float, float]] | None = None
                  ) -> tuple[np.ndarray, np.ndarray, int]:
    """Baseline-subtracted mean waveform aligned on event onsets: (time ms, mean, n used).

    Events whose stretch of trace runs into one of the ``exclude`` windows (a
    stimulus, a current pulse) are left out of the mean.
    """
    pre, post = int(round(pre_ms * 1e-3 * fs)), int(round(post_ms * 1e-3 * fs))
    t = np.arange(-pre, post) / fs * 1e3
    acc = np.zeros(pre + post)
    used = 0
    dirty = np.zeros(len(x) + 1, dtype=np.int64)  # running count of excluded samples
    for a, b in exclude or []:
        dirty[max(0, int((a - t0) * fs)) + 1:max(0, int(np.ceil((b - t0) * fs))) + 1] = 1
    dirty = np.cumsum(dirty)
    for on in np.round((np.asarray(onset_s) - t0) * fs).astype(int):
        if on - pre < 0 or on + post > len(x) or dirty[on + post] != dirty[on - pre]:
            continue
        seg = x[on - pre:on + post]
        acc += seg - seg[:max(1, pre - 2)].mean()
        used += 1
    return t, (acc / used if used else acc), used


MIN_DRIVING_FORCE_MV = 10.0


def driving_force_scale(vm, standard: float = -75.0, reversal: float = 0.0,
                        min_drive: float = MIN_DRIVING_FORCE_MV) -> np.ndarray:
    """Factor that scales an amplitude recorded at ``vm`` to the standard potential.

    NaN where the membrane potential is within ``min_drive`` of the reversal
    potential, or on the other side of it: there the ratio of driving forces
    is huge or negative, and so would be every number derived from it (an
    electrode in the bath or in a model cell sits near 0 mV).
    """
    drive = np.asarray(vm, dtype=float) - reversal
    ref = standard - reversal
    ok = drive * np.sign(ref) >= min_drive
    return np.where(ok, ref / np.where(ok, drive, 1.0), np.nan)


def summarize_events(ev: Events, standard_rmp: float = -75.0, reversal: float = 0.0) -> dict:
    """Summary statistics; amplitudes are also normalised to the standard potential."""
    if len(ev) == 0:
        return dict(n=0, frequency_hz=0.0 if ev.analysed_s > 0 else float("nan"), analysed_s=ev.analysed_s)
    norm = ev.amplitude * driving_force_scale(ev.baseline, standard_rmp, reversal)
    norm = norm[np.isfinite(norm)]
    sd = float(np.std(ev.amplitude, ddof=1)) if len(ev) > 1 else float("nan")
    return dict(
        n=len(ev), analysed_s=ev.analysed_s, frequency_hz=ev.frequency_hz,
        amp_mean=float(ev.amplitude.mean()), amp_sd=sd, amp_median=float(np.median(ev.amplitude)),
        amp_cv=sd / float(ev.amplitude.mean()),
        amp_norm_mean=float(norm.mean()) if len(norm) else float("nan"),
        amp_norm_sd=float(np.std(norm, ddof=1)) if len(norm) > 1 else float("nan"),
        rise_ms_mean=float(np.nanmean(ev.rise_ms)), decay_ms_mean=float(np.nanmean(ev.decay_ms)),
        halfwidth_ms_mean=float(np.nanmean(ev.halfwidth_ms)), rmp_mean=float(ev.baseline.mean()),
    )


class OnlineDetector:
    """Streaming wrapper: feed successive chunks, get each event exactly once."""

    def __init__(self, fs: float, prm: DetectionParams | None = None, block_s: float = 0.5):
        self.fs = fs
        self.prm = prm or DetectionParams()
        self._left = int((self.prm.baseline_ms + 2.0) * 1e-3 * fs)
        self._right = int((12.0 * self.prm.decay_ms + self.prm.peak_window_ms + 2.0) * 1e-3 * fs)
        self._block = int(block_s * fs)
        self._buf = np.zeros(0)
        self._t0 = 0.0  # time of the first buffered sample
        self.total_s = 0.0  # stream time fully analysed so far

    def feed(self, x: np.ndarray, exclude: list[tuple[float, float]] | None = None) -> Events:
        """``exclude``: windows (s, stream time) not to be searched, e.g. around stimuli and current steps."""
        self._buf = np.concatenate((self._buf, np.asarray(x, dtype=float)))
        n = len(self._buf)
        if n < self._left + self._right + self._block:
            return Events()
        rel = [(a - self._t0, b - self._t0) for a, b in exclude or []]
        ev = detect_events(self._buf, self.fs, self.prm, rel, t0=self._t0)
        lo, hi = self._t0 + self._left / self.fs, self._t0 + (n - self._right) / self.fs
        keep = (ev.onset_s >= lo) & (ev.onset_s < hi)
        ev = ev.select(keep)
        searched = ~excluded_mask(n, self.fs, rel, self.prm)
        ev.analysed_s = float(searched[self._left:n - self._right].sum()) / self.fs
        self.total_s += ev.analysed_s
        drop = n - self._left - self._right
        self._buf = self._buf[drop:]
        self._t0 += drop / self.fs
        return ev
