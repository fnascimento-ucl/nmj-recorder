"""Resistance from current steps.

Whenever the current through the electrode changes by a step (the amplifier's
own step command, or the test pulse this program can generate), the resistance
is the change in potential divided by the change in current,

    R (MOhm) = dV (mV) / dI (nA),

taken between a window just before the step and a window after the membrane has
charged. Both are read from the recorded channels, so it does not matter where
the current came from.

What that resistance *is* depends on the amplifier, not on this program: with
the electrode in the bath it is the electrode resistance; in a fibre with the
bridge balanced it is the fibre's input resistance; in a fibre with the bridge
not balanced it is the sum of the two.

A steady current that never changes, or one turned slowly on a knob, gives
nothing to measure: it takes a step.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class StepParams:
    min_step_na: float = 0.05  # smaller changes of current are not taken as steps
    settle_ms: float = 10.0  # wait after the step before measuring (membrane charging)
    average_ms: float = 5.0  # length of the two averaging windows
    edge_ms: float = 1.0  # averaging either side of a point when looking for steps
    guard_ms: float = 0.5  # left out either side of the step itself


def _empty() -> np.ndarray:
    return np.zeros(0)


@dataclass
class Steps:
    """The steps that could be measured, and every step found (measurable or not)."""

    time_s: np.ndarray = field(default_factory=_empty)
    di_na: np.ndarray = field(default_factory=_empty)
    dv_mv: np.ndarray = field(default_factory=_empty)
    r_mohm: np.ndarray = field(default_factory=_empty)
    edges_s: np.ndarray = field(default_factory=_empty)  # every step, including those too close to measure
    edges_na: np.ndarray = field(default_factory=_empty)  # and its approximate size

    def __len__(self) -> int:
        return len(self.time_s)

    def columns(self) -> dict[str, np.ndarray]:
        return {"time_s": self.time_s, "di_na": self.di_na, "dv_mv": self.dv_mv, "r_mohm": self.r_mohm}

    def clear_of(self, windows, prm: "StepParams | None" = None) -> "Steps":
        """Without the measurements that overlap one of ``windows`` (s), e.g. the evoked responses.

        A step made while an EPP is under way would have the EPP in its change of potential.
        """
        w = np.asarray(windows, dtype=float).reshape(-1, 2)
        if len(self) == 0 or len(w) == 0:
            return self
        prm = prm or StepParams()
        w = w[np.argsort(w[:, 0])]
        ends = np.maximum.accumulate(w[:, 1])
        lo = self.time_s - (prm.guard_ms + prm.average_ms) * 1e-3  # what each measurement reads
        hi = self.time_s + (prm.settle_ms + prm.average_ms) * 1e-3
        j = np.searchsorted(w[:, 0], hi) - 1  # the last window that starts before the measurement ends
        keep = ~((j >= 0) & (ends[np.maximum(j, 0)] > lo))
        return Steps(self.time_s[keep], self.di_na[keep], self.dv_mv[keep], self.r_mohm[keep],
                     self.edges_s, self.edges_na)


def _samples(ms: float, fs: float, least: int = 1) -> int:
    return max(least, int(round(ms * 1e-3 * fs)))


def find_edges(im: np.ndarray, fs: float, prm: StepParams | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(sample index, size in nA) of every step in the current trace.

    At each point the mean current just after is compared with the mean just
    before; a step is where that difference exceeds both the smallest step
    asked for and the noise of the difference itself.
    """
    prm = prm or StepParams()
    im = np.asarray(im, dtype=float)
    w, g = _samples(prm.edge_ms, fs, 2), _samples(prm.guard_ms / 2, fs)
    n = len(im)
    none = np.zeros(0, dtype=int), np.zeros(0)
    if n < 4 * (w + g):
        return none
    c = np.concatenate(([0.0], np.cumsum(im)))
    k = np.arange(g + w, n - g - w + 1)
    d = ((c[k + g + w] - c[k + g]) - (c[k - g] - c[k - g - w])) / w
    sigma = 1.4826 * np.median(np.abs(d - np.median(d)))
    idx = np.flatnonzero(np.abs(d) >= max(0.7 * prm.min_step_na, 8.0 * sigma))
    if len(idx) == 0:
        return none
    peaks = [r[np.argmax(np.abs(d[r]))] for r in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)]
    return k[peaks], d[peaks]


def _measure(vm: np.ndarray, im: np.ndarray, fs: float, prm: StepParams, edges: np.ndarray):
    """(edge index, dI, dV) for the edges that can be measured cleanly."""
    a, s, g = _samples(prm.average_ms, fs), _samples(prm.settle_ms, fs), _samples(prm.guard_ms, fs)
    n = len(im)
    cv = np.concatenate(([0.0], np.cumsum(vm)))
    ci = np.concatenate(([0.0], np.cumsum(im)))
    out = []
    for j, e in enumerate(edges):
        b0, b1, a0, a1 = e - g - a, e - g, e + s, e + s + a
        if b0 < 0 or a1 > n:
            continue  # not enough signal either side
        if j > 0 and edges[j - 1] + s > b0:
            continue  # the baseline had not settled after the previous step
        if j + 1 < len(edges) and edges[j + 1] - g < a1:
            continue  # the current changed again before the measurement was over
        di = (ci[a1] - ci[a0] - ci[b1] + ci[b0]) / a
        dv = (cv[a1] - cv[a0] - cv[b1] + cv[b0]) / a
        if abs(di) >= prm.min_step_na:
            out.append((int(e), float(di), float(dv)))
    return out


def measure_steps(vm: np.ndarray, im: np.ndarray, fs: float, prm: StepParams | None = None,
                  t0: float = 0.0) -> Steps:
    """Resistance at every current step in a recording (vm in mV, im in nA)."""
    prm = prm or StepParams()
    vm, im = np.asarray(vm, dtype=float), np.asarray(im, dtype=float)
    edges, sizes = find_edges(im, fs, prm)
    rows = _measure(vm, im, fs, prm, edges)
    di = np.array([r[1] for r in rows])
    dv = np.array([r[2] for r in rows])
    return Steps(time_s=t0 + np.array([r[0] for r in rows]) / fs, di_na=di, dv_mv=dv,
                 r_mohm=dv / di if len(di) else _empty(), edges_s=t0 + edges / fs, edges_na=sizes)


def exclusion_windows(edges_s, edges_na=None, before_s: float = 0.002, after_s: float = 0.012,
                      max_pulse_s: float = 1.0) -> list[tuple[float, float]]:
    """Stretches where spontaneous events must not be looked for.

    Around every step the potential is still changing. A step undone by an equal
    and opposite one within ``max_pulse_s`` is a pulse, and is left out whole:
    while it lasts the recorded potential may include the voltage drop across
    the electrode, which would falsify the driving-force normalisation.
    """
    t = np.asarray(edges_s, dtype=float)
    size = np.zeros(len(t)) if edges_na is None else np.asarray(edges_na, dtype=float)
    out, j = [], 0
    while j < len(t):
        k = j
        if (j + 1 < len(t) and t[j + 1] - t[j] <= max_pulse_s and size[j] * size[j + 1] < 0
                and abs(size[j] + size[j + 1]) <= 0.25 * max(abs(size[j]), abs(size[j + 1]))):
            k = j + 1  # the next step undoes this one
        out.append((float(t[j]) - before_s, float(t[k]) + after_s))
        j = k + 1
    return out


def summarize_steps(steps: Steps) -> dict:
    """Median resistance and its spread over the measured steps."""
    r = steps.r_mohm[np.isfinite(steps.r_mohm)]
    if len(r) == 0:
        return {"n": 0}
    q1, q3 = np.percentile(r, [25, 75])
    return {"n": int(len(r)), "r_median_mohm": float(np.median(r)), "r_q1_mohm": float(q1), "r_q3_mohm": float(q3),
            "di_median_na": float(np.median(np.abs(steps.di_na)))}


class OnlineResistance:
    """Streaming version: feed successive chunks, get each measured step exactly once.

    Every step is also remembered from the moment it is seen (before its
    resistance can be measured), so that ``windows`` can tell the event
    detector which stretches to leave out.
    """

    def __init__(self, fs: float, prm: StepParams | None = None):
        self.fs = fs
        self.prm = prm or StepParams()
        p = self.prm
        a, s, g = _samples(p.average_ms, fs), _samples(p.settle_ms, fs), _samples(p.guard_ms, fs)
        w = _samples(p.edge_ms, fs, 2)
        self._ahead = s + a + 2 * g + 2 * w  # signal needed after a step before it can be judged
        self._behind = 2 * g + a + s + 2 * w  # signal needed before it
        self._tol = 2 * w  # the same step is found within this many samples from one chunk to the next
        self._vm = np.zeros(0)
        self._im = np.zeros(0)
        self._n0 = 0  # stream index of the first buffered sample
        self._done = -(10 ** 9)  # stream index up to which steps have been judged
        self._edges: deque[tuple[int, float]] = deque(maxlen=600)  # (stream index, nA) of the latest steps

    def feed(self, vm: np.ndarray, im: np.ndarray) -> Steps:
        self._vm = np.concatenate((self._vm, np.asarray(vm, dtype=float)))
        self._im = np.concatenate((self._im, np.asarray(im, dtype=float)))
        n, fs, start = len(self._im), self.fs, self._n0
        edges, sizes = find_edges(self._im, fs, self.prm)
        for e, size in zip(edges.tolist(), sizes.tolist()):
            i = start + e
            if self._edges and i <= self._edges[-1][0] + self._tol:
                # seen before; if it was first caught at the very end of a chunk, it is now seen whole
                if i >= self._edges[-1][0] - self._tol and abs(size) > abs(self._edges[-1][1]):
                    self._edges[-1] = (i, size)
                continue
            self._edges.append((i, size))
        limit = n - self._ahead  # steps before this point have all the signal they need
        rows = [(start + r[0], r[1], r[2]) for r in _measure(self._vm, self._im, fs, self.prm, edges)
                if r[0] < limit and start + r[0] > self._done + self._tol]
        judged = edges[edges < limit]
        if len(judged):
            self._done = max(self._done, start + int(judged[-1]))
        keep = self._ahead + self._behind
        if n > keep:  # keep enough signal for the steps still waiting to be judged
            self._vm, self._im = self._vm[n - keep:], self._im[n - keep:]
            self._n0 += n - keep
        if not rows:
            return Steps()
        di = np.array([r[1] for r in rows])
        dv = np.array([r[2] for r in rows])
        return Steps(time_s=np.array([r[0] for r in rows]) / fs, di_na=di, dv_mv=dv, r_mohm=dv / di)

    def windows(self, since_s: float = 0.0, **kwargs) -> list[tuple[float, float]]:
        """Exclusion windows (see ``exclusion_windows``) for the steps seen after ``since_s``."""
        recent = [(i / self.fs, size) for i, size in self._edges if i / self.fs >= since_s - 2.0]
        return exclusion_windows([t for t, _ in recent], [s for _, s in recent], **kwargs)
