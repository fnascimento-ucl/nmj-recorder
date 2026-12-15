"""Hardware abstraction shared by the simulator and the CED 1401 back-end.

Two ways of acquiring are exposed, both clocked by the interface itself:

* continuous (gap-free): ``start_continuous`` then ``read_available`` repeatedly;
* sweeps: ``arm_sweep``, ``trigger_sweep``, poll ``sweep_ready``, ``read_sweep``.

ADC data are always returned as raw int16 counts shaped [frames, channels];
DAC waveforms are given in volts shaped [frames, dacs] and are played at the
per-channel sample rate, starting on the same trigger as the ADC.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


class DeviceError(RuntimeError):
    """Raised for any hardware or driver problem, with a message fit for the user."""


@dataclass
class DeviceInfo:
    name: str
    model: str
    n_adc: int
    n_dac: int
    adc_range_v: float
    dac_range_v: float
    max_aggregate_rate_hz: float
    memory_bytes: int = 0
    serial: str = ""
    details: dict = field(default_factory=dict)


def volts_to_counts(volts: np.ndarray, range_v: float) -> np.ndarray:
    counts = np.round(np.asarray(volts, dtype=np.float64) / range_v * 32768.0)
    return np.clip(counts, -32768, 32767).astype(np.int16)


class AcquisitionDevice(ABC):
    info: DeviceInfo
    overruns: int = 0  # data-loss events since the last start
    channel_skew_s: float = 0.0  # sampling delay between successive channels of a frame

    @abstractmethod
    def open(self) -> None: ...

    @abstractmethod
    def close(self) -> None: ...

    @abstractmethod
    def actual_rate(self, rate_hz: float, n_channels: int) -> float:
        """Per-channel rate the hardware will really use for a requested rate."""

    def actual_skew(self, rate_hz: float, n_channels: int) -> float:
        """Delay between successive channels of one frame (0 for simultaneous sampling)."""
        return 0.0

    @abstractmethod
    def start_continuous(self, adc_channels: Sequence[int], rate_hz: float,
                         dac_channels: Sequence[int] = (), dac_wave: np.ndarray | None = None) -> float:
        """Start gap-free sampling; an optional DAC waveform repeats for ever. Returns the rate."""

    @abstractmethod
    def read_available(self) -> np.ndarray:
        """New frames since the last call, int16 [n, channels] (n may be 0)."""

    @abstractmethod
    def arm_sweep(self, adc_channels: Sequence[int], rate_hz: float, n_samples: int,
                  dac_channels: Sequence[int] = (), dac_wave: np.ndarray | None = None,
                  external_trigger: bool = False) -> float:
        """Prepare one sweep; nothing runs until the trigger. Returns the rate."""

    @abstractmethod
    def trigger_sweep(self) -> None:
        """Start the armed sweep now (no effect when waiting for an external trigger)."""

    @abstractmethod
    def sweep_ready(self) -> bool: ...

    @abstractmethod
    def read_sweep(self) -> np.ndarray:
        """The completed sweep, int16 [n_samples, channels]."""

    @abstractmethod
    def stop(self) -> None:
        """Stop any acquisition and return the DACs to 0 V."""

    @abstractmethod
    def set_dac(self, channel: int, volts: float) -> None: ...

    @abstractmethod
    def read_adc(self, channel: int) -> float:
        """One immediate reading, in volts at the ADC input."""
