"""Stimulus protocols: pulse trains turned into a DAC waveform for one sweep.

The waveform is played by the interface at the same rate as each ADC channel
and started by the same trigger, so pulse ``i`` falls on sample ``i`` of the
recording (plus the rig's measured DAC latency).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .config import OutputConfig


@dataclass
class PulseTrain:
    output: str  # name of an OutputConfig
    start_s: float = 0.05  # onset of the first pulse within the sweep
    n_pulses: int = 1
    rate_hz: float = 50.0  # used when n_pulses > 1
    width_s: float = 0.0005  # TTL: trigger pulse width; analogue: pulse duration
    amplitude: float = 1.0  # analogue outputs only, in the output's units

    def times(self) -> np.ndarray:
        if self.n_pulses <= 1:
            return np.array([self.start_s])
        return self.start_s + np.arange(self.n_pulses) / self.rate_hz


@dataclass
class Protocol:
    name: str = "Single EPP"
    sweep_duration_s: float = 0.2
    n_sweeps: int = 20
    sweep_interval_s: float = 2.0  # start to start
    trains: list[PulseTrain] = field(default_factory=list)
    external_trigger: bool = False  # sweeps started by a TTL on the Trigger input

    # ---- geometry ----------------------------------------------------
    def n_samples(self, fs: float) -> int:
        n = int(round(self.sweep_duration_s * fs))
        return n + (n % 2)  # the 1401 needs an even number of points

    def stim_samples(self, fs: float, output: str | None = None) -> np.ndarray:
        """Sample index of every pulse onset (sorted), for one output or all."""
        idx = [np.round(t.times() * fs).astype(int) for t in self.trains
               if output is None or t.output == output]
        if not idx:
            return np.zeros(0, dtype=int)
        return np.unique(np.concatenate(idx))

    def stim_times(self, fs: float, output: str | None = None) -> np.ndarray:
        return self.stim_samples(fs, output) / fs

    # ---- waveform ----------------------------------------------------
    def build_dac(self, fs: float, outputs: list[OutputConfig]) -> tuple[list[int], np.ndarray]:
        """Return (dac channel numbers, waveform in volts [n_samples, n_dac])."""
        used = [o for o in outputs if o.enabled and any(t.output == o.name for t in self.trains)]
        n = self.n_samples(fs)
        wave = np.zeros((n, len(used)), dtype=np.float32)
        for col, out in enumerate(used):
            for train in self.trains:
                if train.output != out.name:
                    continue
                width = max(1, int(round(train.width_s * fs)))
                level = out.volts(train.amplitude)
                for start in np.round(train.times() * fs).astype(int):
                    wave[start:start + width, col] = level
        if n:
            wave[-1, :] = 0.0  # always return to rest at the end of the sweep
        return [o.dac for o in used], wave

    def validate(self, fs: float, outputs: list[OutputConfig]) -> list[str]:
        problems = []
        names = {o.name for o in outputs if o.enabled}
        if self.sweep_duration_s <= 0:
            problems.append("Sweep duration must be positive.")
        if self.n_sweeps < 1:
            problems.append("At least one sweep is needed.")
        if not self.external_trigger and self.sweep_interval_s < self.sweep_duration_s + 0.02:
            problems.append("Sweep interval must exceed the sweep duration by at least 20 ms.")
        for t in self.trains:
            if t.output not in names:
                problems.append(f"Output '{t.output}' is not defined or not enabled in the rig settings.")
            if t.n_pulses > 1 and t.rate_hz <= 0:
                problems.append("Train rate must be positive.")
            if t.n_pulses > 1 and t.rate_hz > 0 and t.width_s >= 1.0 / t.rate_hz:
                problems.append("Pulse width is longer than the interval between pulses.")
            if t.width_s * fs < 1:
                problems.append(f"Pulse width is shorter than one sample ({1e6 / fs:.0f} us).")
            last = float(t.times()[-1]) + t.width_s
            if t.start_s < 0 or last >= self.sweep_duration_s - 1.0 / fs:
                problems.append("A pulse falls outside the sweep.")
        return problems

    # ---- persistence -------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Protocol":
        d = dict(d)
        d["trains"] = [PulseTrain(**t) for t in d.get("trains", [])]
        return cls(**d)


def presets(output: str = "Nerve stim") -> dict[str, Protocol]:
    """Standard NMJ protocols. Stimulus intensity and width are set on the stimulator."""
    return {
        "Single EPP, 0.5 Hz": Protocol(
            "Single EPP, 0.5 Hz", sweep_duration_s=0.2, n_sweeps=30, sweep_interval_s=2.0,
            trains=[PulseTrain(output, start_s=0.05)]),
        "Paired pulse, 20 ms": Protocol(
            "Paired pulse, 20 ms", sweep_duration_s=0.25, n_sweeps=20, sweep_interval_s=5.0,
            trains=[PulseTrain(output, start_s=0.05, n_pulses=2, rate_hz=50.0)]),
        "Train 50 Hz, 1 s": Protocol(
            "Train 50 Hz, 1 s", sweep_duration_s=1.5, n_sweeps=3, sweep_interval_s=30.0,
            trains=[PulseTrain(output, start_s=0.1, n_pulses=50, rate_hz=50.0)]),
        "Train 100 Hz, 0.5 s": Protocol(
            "Train 100 Hz, 0.5 s", sweep_duration_s=1.0, n_sweeps=3, sweep_interval_s=30.0,
            trains=[PulseTrain(output, start_s=0.1, n_pulses=50, rate_hz=100.0)]),
    }
