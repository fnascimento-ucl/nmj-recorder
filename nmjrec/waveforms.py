"""Shared waveform helpers."""
from __future__ import annotations

import numpy as np


def biexp_kernel(fs: float, rise_ms: float, decay_ms: float, length_ms: float | None = None) -> np.ndarray:
    """Bi-exponential synaptic potential, unit peak, starting at its onset.

    ``rise_ms`` and ``decay_ms`` are time constants. The default length is
    6 decay time constants, long enough for the tail to fall below 0.3 %.
    """
    if decay_ms <= rise_ms:
        raise ValueError("decay time constant must be longer than the rise time constant")
    if length_ms is None:
        length_ms = 6.0 * decay_ms
    n = max(4, int(round(length_ms * 1e-3 * fs)))
    t = np.arange(n) / fs * 1e3
    k = np.exp(-t / decay_ms) - np.exp(-t / rise_ms)
    return k / k.max()
