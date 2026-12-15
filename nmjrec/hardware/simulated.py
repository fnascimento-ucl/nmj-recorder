"""A simulated nerve-muscle preparation behind the same interface as the 1401.

The model produces a membrane potential with resting drift and noise,
spontaneous MEPPs (Poisson), and nerve-evoked EPPs whenever the stimulus DAC
shows a rising TTL edge. EPPs are built from Poisson-distributed quanta, summed
non-linearly (the inverse of the McLachlan & Martin correction) and depress
during trains, so the analysis can be checked against known ground truth.

Injected current (from the current-command DAC, or from ``manual_pulse``, which
stands for the amplifier's own step command) drops across the electrode at once
and charges the fibre with its time constant, and appears on the Im channel.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.signal import lfilter

from ..config import RigConfig
from ..waveforms import biexp_kernel
from .base import AcquisitionDevice, DeviceError, DeviceInfo


@dataclass
class NMJParams:
    rmp_mv: float = -72.0
    drift_sd_mv: float = 0.4
    drift_tau_s: float = 20.0
    noise_mv: float = 0.06
    mepp_rate_hz: float = 1.5
    mepp_amp_mv: float = 0.9  # mean MEPP amplitude at the standard potential
    mepp_cv: float = 0.25
    rise_ms: float = 0.4
    decay_ms: float = 3.0
    quantal_content: float = 40.0
    release_fraction: float = 0.06  # resource used per stimulus (train depression)
    recovery_s: float = 3.0
    latency_ms: float = 1.5
    artifact_mv: float = 3.0
    reversal_mv: float = 0.0
    nls_factor: float = 0.8
    standard_rmp_mv: float = -75.0
    electrode_mohm: float = 15.0  # sharp electrode
    input_mohm: float = 0.6  # fibre input resistance
    tau_m_ms: float = 2.0  # fibre membrane time constant
    bridge_balance: float = 0.0  # fraction of the electrode's voltage drop removed by the amplifier (0-1)
    im_noise_na: float = 0.01


class NMJModel:
    """Sample-by-sample generator that keeps its state between chunks."""

    def __init__(self, fs: float, params: NMJParams, rng: np.random.Generator):
        self.fs = fs
        self.p = params
        self.rng = rng
        self.kernel = biexp_kernel(fs, params.rise_ms, params.decay_ms)
        self.lat = int(round(params.latency_ms * 1e-3 * fs))
        self.art = max(1, int(round(150e-6 * fs)))
        self.margin = len(self.kernel) + self.lat + 2 * self.art + 2
        self.carry = np.zeros(self.margin)
        self.drift = 0.0
        self.resource = 1.0
        self.t_last_stim = -1e9
        self.frames = 0  # model time, in samples
        self.truth: dict[str, list] = {"mepp_t": [], "mepp_amp": [], "epp_t": [], "epp_quanta": [], "epp_amp": []}

    def skip(self, seconds: float) -> None:
        """Advance model time without producing samples (gap between sweeps)."""
        self.frames += int(max(0.0, seconds) * self.fs)

    def _quanta(self, n: int, vm: float) -> np.ndarray:
        p = self.p
        q = self.rng.normal(p.mepp_amp_mv, p.mepp_cv * p.mepp_amp_mv, n)
        q = np.clip(q, 0.05, None)
        return q * (vm - p.reversal_mv) / (p.standard_rmp_mv - p.reversal_mv)

    def generate(self, n: int, stim_idx: Sequence[int] = ()) -> np.ndarray:
        """Membrane potential (mV) for the next ``n`` samples."""
        p, fs, rng = self.p, self.fs, self.rng
        K = len(self.kernel)
        buf = np.zeros(n + self.margin)
        buf[:self.margin] += self.carry

        a = math.exp(-(n / fs) / p.drift_tau_s)
        new_drift = self.drift * a + p.drift_sd_mv * math.sqrt(1 - a * a) * rng.standard_normal()
        base = p.rmp_mv + np.linspace(self.drift, new_drift, n, endpoint=False)
        self.drift = new_drift

        for i in np.sort(rng.integers(0, n, rng.poisson(p.mepp_rate_hz * n / fs))):
            q = float(self._quanta(1, base[i])[0])
            buf[i:i + K] += q * self.kernel
            self.truth["mepp_t"].append((self.frames + i) / fs)
            self.truth["mepp_amp"].append(q)

        for s in stim_idx:
            t = (self.frames + s) / fs
            self.resource = 1.0 - (1.0 - self.resource) * math.exp(-(t - self.t_last_stim) / p.recovery_s)
            m = p.quantal_content * self.resource
            self.resource *= 1.0 - p.release_fraction
            self.t_last_stim = t
            nq = int(rng.poisson(m))
            v_lin = float(self._quanta(nq, base[s]).sum()) if nq else 0.0
            drive = abs(base[s] - p.reversal_mv)
            v = v_lin / (1.0 + p.nls_factor * v_lin / drive)  # non-linear summation
            buf[s + self.lat:s + self.lat + K] += v * self.kernel
            buf[s:s + self.art] += p.artifact_mv
            buf[s + self.art:s + 2 * self.art] -= 0.5 * p.artifact_mv
            self.truth["epp_t"].append(t)
            self.truth["epp_quanta"].append(nq)
            self.truth["epp_amp"].append(v)

        out = base + buf[:n] + rng.normal(0.0, p.noise_mv, n)
        self.carry = buf[n:].copy()
        self.frames += n
        return out


class SimulatedDevice(AcquisitionDevice):
    """Drop-in replacement for the 1401, paced by the wall clock when ``realtime``."""

    def __init__(self, realtime: bool = True, seed: int | None = None, params: NMJParams | None = None):
        self.realtime = realtime
        self.params = params or NMJParams()
        self.rng = np.random.default_rng(seed)
        self.info = DeviceInfo("Simulated NMJ rig", "sim", n_adc=8, n_dac=4, adc_range_v=5.0, dac_range_v=5.0,
                               max_aggregate_rate_hz=500e3, memory_bytes=32 << 20)
        self.signal_map: dict[int, tuple[str, float]] = {0: ("vm", 0.010), 1: ("im", 0.100)}
        self.loopback: dict[int, int] = {}  # adc input -> dac output wired to it
        self.stim_dac = 0
        self.current_dac: tuple[int, float] | None = None  # (DAC, nA per volt) wired to the current command
        self.manual_pulse: tuple[float, float, float] | None = None  # (nA, period s, width s) from the amplifier
        self._membrane = np.zeros(1)  # state of the fibre's RC between chunks
        self.virtual_gap_s = 2.0  # model time between sweeps when not real-time
        self.chunk_frames = 0  # frames per read when not real-time (0 = 0.1 s)
        self.model: NMJModel | None = None
        self.overruns = 0
        self._mode = "idle"
        self._open = False
        self._dac_levels: dict[int, float] = {}
        self._sweep: np.ndarray | None = None
        self._armed: tuple | None = None
        self._last_trigger = None

    # ---- configuration -------------------------------------------------
    def apply_rig(self, rig: RigConfig) -> None:
        self.signal_map = {c.adc: (c.role, c.volts_per_unit) for c in rig.channels}
        nerve, cur = rig.nerve_output(), rig.current_output()
        if nerve is not None:
            self.stim_dac = nerve.dac
        self.current_dac = (cur.dac, cur.units_per_volt) if cur else None

    def open(self) -> None:
        self._open = True

    def close(self) -> None:
        self.stop()
        self._open = False

    def actual_rate(self, rate_hz: float, n_channels: int) -> float:
        return float(rate_hz)

    # ---- helpers ---------------------------------------------------------
    def _setup(self, adc_channels: Sequence[int], rate_hz: float) -> None:
        if not self._open:
            raise DeviceError("The simulated device is not open.")
        if self._mode != "idle":
            raise DeviceError("The device is already acquiring.")
        if not adc_channels:
            raise DeviceError("No ADC channel selected.")
        self._adc = list(adc_channels)
        self._fs = float(rate_hz)
        if self.model is None or self.model.fs != self._fs:
            self.model = NMJModel(self._fs, self.params, self.rng)

    def _edges(self, dac_channels: Sequence[int], wave: np.ndarray | None) -> np.ndarray:
        if wave is None or self.stim_dac not in dac_channels:
            return np.zeros(0, dtype=int)
        w = wave[:, list(dac_channels).index(self.stim_dac)]
        high = w >= 2.5
        edges = np.flatnonzero(high[1:] & ~high[:-1]) + 1
        return np.concatenate(([0], edges)) if high[0] else edges

    def _current(self, n: int, dac_seg: np.ndarray | None, dac_channels: Sequence[int],
                 start: int | None) -> np.ndarray:
        """Injected current (nA) for the next ``n`` samples; ``start`` is their index in a gap-free run."""
        i_na = np.zeros(n)
        if self.current_dac is not None and dac_seg is not None and self.current_dac[0] in dac_channels:
            dac, na_per_volt = self.current_dac
            i_na += dac_seg[:, list(dac_channels).index(dac)].astype(float) * na_per_volt
        if self.manual_pulse is not None and start is not None:
            amp, period, width = self.manual_pulse
            phase = (np.arange(start, start + n) / self._fs) % period
            i_na[(phase >= 0.25 * period) & (phase < 0.25 * period + width)] += amp
        return i_na

    def _synthesize(self, n: int, stim_idx: Sequence[int], dac_seg: np.ndarray | None,
                    dac_channels: Sequence[int], start: int | None = None) -> np.ndarray:
        p = self.params
        vm = self.model.generate(n, stim_idx)
        i_na = self._current(n, dac_seg, dac_channels, start)
        if i_na.any() or self._membrane.any():
            alpha = 1.0 - math.exp(-1.0 / (p.tau_m_ms * 1e-3 * self._fs))
            fibre, self._membrane = lfilter([alpha], [1.0, alpha - 1.0], i_na * p.input_mohm, zi=self._membrane)
            vm = vm + fibre + i_na * p.electrode_mohm * (1.0 - p.bridge_balance)
        out = np.empty((n, len(self._adc)), dtype=np.int16)
        full = self.info.adc_range_v
        for col, adc in enumerate(self._adc):
            role, vpu = self.signal_map.get(adc, ("aux", 1.0))
            if adc in self.loopback and dac_seg is not None and self.loopback[adc] in dac_channels:
                volts = dac_seg[:, list(dac_channels).index(self.loopback[adc])].astype(float)
            elif role == "vm":
                volts = vm * vpu
            elif role == "im":
                volts = (i_na + self.rng.normal(0.0, p.im_noise_na, n)) * vpu
            else:
                volts = self.rng.normal(0.0, 0.001, n)
            out[:, col] = np.clip(np.round(volts / full * 32768.0), -32768, 32767)
        return out

    # ---- continuous --------------------------------------------------------
    def start_continuous(self, adc_channels, rate_hz, dac_channels=(), dac_wave=None) -> float:
        self._setup(adc_channels, rate_hz)
        self._dac_channels = list(dac_channels)
        self._dac_wave = dac_wave
        self._stim_edges = self._edges(dac_channels, dac_wave)
        self._period = len(dac_wave) if dac_wave is not None else 0
        self._delivered = 0
        self._membrane = np.zeros(1)
        self._t0 = time.perf_counter()
        self.overruns = 0
        self._mode = "continuous"
        return self._fs

    def read_available(self) -> np.ndarray:
        if self._mode != "continuous":
            raise DeviceError("Continuous sampling is not running.")
        if self.realtime:
            due = int((time.perf_counter() - self._t0) * self._fs) - self._delivered
            n = min(due, int(self._fs))
        else:
            n = self.chunk_frames or int(self._fs // 10)
        if n <= 0:
            return np.empty((0, len(self._adc)), dtype=np.int16)
        a, b = self._delivered, self._delivered + n
        stim_idx: list[int] = []
        dac_seg = None
        if self._period:
            for k in range(a // self._period, (b - 1) // self._period + 1):
                for e in self._stim_edges:
                    idx = k * self._period + int(e)
                    if a <= idx < b:
                        stim_idx.append(idx - a)
            dac_seg = self._dac_wave[(np.arange(a, b) - 1) % self._period]  # one-sample DAC latency
        data = self._synthesize(n, stim_idx, dac_seg, self._dac_channels, start=a)
        self._delivered = b
        return data

    # ---- sweeps ---------------------------------------------------------------
    def arm_sweep(self, adc_channels, rate_hz, n_samples, dac_channels=(), dac_wave=None,
                  external_trigger=False) -> float:
        self._setup(adc_channels, rate_hz)
        if dac_wave is not None and len(dac_wave) != n_samples:
            raise DeviceError("DAC waveform length must equal the sweep length.")
        self._armed = (int(n_samples), list(dac_channels), dac_wave, bool(external_trigger))
        self._sweep = None
        self._mode = "sweep"
        return self._fs

    def trigger_sweep(self) -> None:
        if self._mode != "sweep" or self._armed is None:
            raise DeviceError("No sweep is armed.")
        n, dac_channels, wave, external = self._armed
        now = time.perf_counter()
        if self._last_trigger is not None:
            gap = (now - self._last_trigger) if self.realtime else self.virtual_gap_s
            self.model.skip(gap - n / self._fs)
        self._last_trigger = now
        dac_seg = None
        if wave is not None:
            dac_seg = np.vstack([np.zeros((1, wave.shape[1]), dtype=wave.dtype), wave[:-1]])
        self._membrane = np.zeros(1)
        self._sweep = self._synthesize(n, self._edges(dac_channels, wave), dac_seg, dac_channels, start=0)
        wait = (n / self._fs + (0.3 if external else 0.0)) if self.realtime else 0.0
        self._ready_at = now + wait
        self._armed = None

    def sweep_ready(self) -> bool:
        return self._sweep is not None and time.perf_counter() >= self._ready_at

    def read_sweep(self) -> np.ndarray:
        if self._sweep is None:
            raise DeviceError("No sweep data available.")
        data, self._sweep = self._sweep, None
        self._mode = "idle"
        return data

    # ---- misc --------------------------------------------------------------------
    def stop(self) -> None:
        self._mode = "idle"
        self._sweep = None
        self._armed = None
        self._dac_levels = {}

    def set_dac(self, channel: int, volts: float) -> None:
        self._dac_levels[channel] = float(volts)

    def read_adc(self, channel: int) -> float:
        role, vpu = self.signal_map.get(channel, ("aux", 1.0))
        if channel in self.loopback:
            return self._dac_levels.get(self.loopback[channel], 0.0)
        if role == "vm":
            return (self.params.rmp_mv + self.rng.normal(0, self.params.noise_mv)) * vpu
        return float(self.rng.normal(0.0, 0.001))
