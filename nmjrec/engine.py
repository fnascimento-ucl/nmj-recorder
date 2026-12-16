"""Acquisition engine.

Runs the device in a worker thread, converts counts to physical units, writes
the recording file and reports progress through plain callbacks (the GUI wraps
them in Qt signals). All timing inside a sweep, and all timing of a continuous
recording, comes from the interface's own clock; only the interval *between*
sweeps is timed by the PC (to about a millisecond).
"""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .abf import export_abf
from .config import RigConfig
from .hardware.base import AcquisitionDevice, DeviceError
from .protocol import Protocol
from .storage import RecordingWriter


@dataclass
class DataBlock:
    t0: float  # time of the first frame, s from the start of the run
    data: np.ndarray  # float32 [frames, channels], physical units


@dataclass
class SweepData:
    index: int
    n_total: int
    start_s: float  # s from the start of the protocol
    data: np.ndarray  # float32 [samples, channels], physical units
    stim_s: np.ndarray  # stimulus onsets within the sweep, latency-corrected


def _noop(*_a, **_k):
    return None


class Engine:
    def __init__(self, device: AcquisitionDevice, rig: RigConfig):
        self.device = device
        self.rig = rig
        self.state = "idle"  # "idle" | "monitor" | "recording" | "protocol"
        self.fs = float(rig.sample_rate_hz)
        self.last_file: Path | None = None
        self.last_error: str | None = None
        self.frames = 0  # frames delivered in the current continuous run
        self.channels = rig.active_channels()
        self.on_block = _noop  # (DataBlock)
        self.on_sweep = _noop  # (SweepData)
        self.on_state = _noop  # (state, info dict)
        self.on_error = _noop  # (message)
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._notes: queue.Queue[tuple[float, str]] = queue.Queue()
        self._t_start = 0.0

    # ---- public API ---------------------------------------------------
    @property
    def busy(self) -> bool:
        return self.state != "idle"

    @property
    def elapsed_s(self) -> float:
        if self.state in ("monitor", "recording"):
            return self.frames / self.fs
        if self.state == "protocol":
            return time.perf_counter() - self._t_start
        return 0.0

    def start_continuous(self, record_path: Path | str | None = None, meta: dict | None = None,
                         stim: Protocol | None = None) -> None:
        """Gap-free acquisition; recorded when ``record_path`` is given.

        ``stim`` (optional) is one stimulus period: its waveform repeats for ever
        on the interface's clock, so every stimulus time is known exactly.
        """
        chans = self._prepare()
        dac_channels, wave, times, period = [], None, {}, None
        if stim is not None:
            self._check_protocol(stim)
            dac_channels, wave = stim.build_dac(self.fs, self.rig.outputs)
            period = len(wave) / self.fs
            times = {o.name: stim.stim_times(self.fs, o.name) for o in self.rig.outputs
                     if o.enabled and len(stim.stim_samples(self.fs, o.name))}
        writer = None
        if record_path is not None:
            writer = self._writer("continuous", record_path, chans, meta, stim)
            if stim is not None:
                writer.set_stimulus(times, dac_channels, wave, period_s=period, latency_s=self.rig.dac_latency_s)
        self._launch("recording" if writer else "monitor", self._run_continuous, writer, dac_channels, wave)

    def start_protocol(self, protocol: Protocol, record_path: Path | str | None = None,
                       meta: dict | None = None, include_current: bool = False) -> None:
        """Run a sweep protocol; recorded when ``record_path`` is given.

        The current channel (role ``im``) is neither sampled nor stored unless
        ``include_current`` is set: evoked sweeps are about the potential.
        """
        chans = self._prepare(skip_roles=() if include_current else ("im",))
        self._check_protocol(protocol)
        dac_channels, wave = protocol.build_dac(self.fs, self.rig.outputs)
        writer = None
        if record_path is not None:
            writer = self._writer("episodic", record_path, chans, meta, protocol,
                                  n_samples=protocol.n_samples(self.fs))
            times = {o.name: protocol.stim_times(self.fs, o.name) for o in self.rig.outputs
                     if o.enabled and len(protocol.stim_samples(self.fs, o.name))}
            writer.set_stimulus(times, dac_channels, wave, latency_s=self.rig.dac_latency_s)
        self._launch("protocol", self._run_protocol, writer, protocol, dac_channels, wave)

    def stop(self, wait: bool = True) -> None:
        self._stop.set()
        t = self._thread
        if wait and t is not None and t is not threading.current_thread():
            t.join(timeout=10.0)

    def add_note(self, text: str) -> float:
        """Attach a time-stamped note to the recording in progress."""
        t = self.elapsed_s
        self._notes.put((t, text))
        return t

    # ---- set-up ---------------------------------------------------------
    def _prepare(self, skip_roles: tuple[str, ...] = ()):
        if self.busy:
            raise DeviceError("An acquisition is already running.")
        problems = self.rig.validate()
        if problems:
            raise DeviceError("Rig settings: " + " ".join(problems))
        chans = [c for c in self.rig.active_channels() if c.role not in skip_roles]
        self.channels = chans  # the channels of this run, in the order of the data columns
        info = self.device.info
        for c in chans:
            if not 0 <= c.adc < info.n_adc:
                raise DeviceError(f"Channel '{c.name}' uses ADC {c.adc}, but the interface has inputs 0-{info.n_adc - 1}.")
        if self.rig.sample_rate_hz * len(chans) > info.max_aggregate_rate_hz:
            raise DeviceError(f"{self.rig.sample_rate_hz / 1e3:g} kHz on {len(chans)} channels is beyond this "
                              f"interface ({info.max_aggregate_rate_hz / 1e3:g} kHz in total).")
        self.fs = self.device.actual_rate(self.rig.sample_rate_hz, len(chans))
        range_v = info.adc_range_v
        self._adc = [c.adc for c in chans]
        self._scale = np.array([c.units_per_count(range_v) for c in chans], dtype=np.float32)
        self._offset = np.array([c.offset for c in chans], dtype=np.float32)
        return chans

    def _check_protocol(self, protocol: Protocol) -> None:
        problems = protocol.validate(self.fs, self.rig.outputs)
        if problems:
            raise DeviceError("Protocol: " + " ".join(problems))
        info = self.device.info
        for o in self.rig.outputs:
            if o.enabled and not 0 <= o.dac < info.n_dac:
                raise DeviceError(f"Output '{o.name}' uses DAC {o.dac}, but the interface has DACs 0-{info.n_dac - 1}.")

    def _writer(self, mode, path, chans, meta, protocol, n_samples=None) -> RecordingWriter:
        info = self.device.info
        n = len(chans)
        skew = self.device.actual_skew(self.fs, n)
        writer = RecordingWriter(path, mode, self.fs, chans, info.adc_range_v, n_samples=n_samples,
                                 channel_skew_s=skew, rig=self.rig.to_dict(),
                                 protocol=protocol.to_dict() if protocol else None, meta=meta, device=asdict(info))
        self.last_file = Path(path)
        return writer

    def _launch(self, state: str, target, *args) -> None:
        if not args[-2]:  # no DAC channel in use: no waveform either
            args = (*args[:-1], None)
        self._stop.clear()
        self.last_error = None
        self.frames = 0
        self._t_start = time.perf_counter()
        while not self._notes.empty():
            self._notes.get_nowait()
        self.state = state
        self.on_state(state, {"fs": self.fs, "file": str(self.last_file) if args[0] is not None else None})
        self._thread = threading.Thread(target=target, args=args, name="nmjrec-acquisition", daemon=True)
        self._thread.start()

    # ---- worker threads ----------------------------------------------------
    def _scaled(self, raw: np.ndarray) -> np.ndarray:
        return raw.astype(np.float32) * self._scale - self._offset

    def _drain_notes(self, writer: RecordingWriter | None) -> None:
        while True:
            try:
                t, text = self._notes.get_nowait()
            except queue.Empty:
                return
            if writer is not None:
                writer.add_note(t, text)

    def _finish(self, writer: RecordingWriter | None, info: dict) -> None:
        try:
            self.device.stop()
        except Exception as exc:  # the run is over either way; report, do not mask
            self.last_error = self.last_error or str(exc)
        if writer is not None:
            self._drain_notes(writer)
            writer.close()
            if self.rig.save_abf and (writer.frames_written or writer.sweeps_written):
                try:
                    info["abf"] = str(export_abf(writer.path))
                except Exception as exc:  # the recording itself is safe in its own file
                    info["abf_error"] = f"The ABF copy could not be written: {exc}"
        self.state = "idle"
        if self.last_error:
            self.on_error(self.last_error)
        self.on_state("idle", info)

    def _run_continuous(self, writer, dac_channels, wave) -> None:
        dev = self.device
        overruns = 0
        try:
            dev.start_continuous(self._adc, self.fs, dac_channels, wave)
            while not self._stop.is_set():
                raw = dev.read_available()
                if len(raw):
                    if writer is not None:
                        writer.append(raw)
                    self.on_block(DataBlock(self.frames / self.fs, self._scaled(raw)))
                    self.frames += len(raw)
                if dev.overruns != overruns:
                    overruns = dev.overruns
                    msg = f"Data were lost at {self.frames / self.fs:.2f} s (the PC read the interface too slowly)."
                    if writer is not None:
                        writer.add_note(self.frames / self.fs, "DATA LOSS: " + msg)
                    self.on_error(msg)
                self._drain_notes(writer)
                time.sleep(0.02)
        except Exception as exc:
            self.last_error = str(exc)
        finally:
            self._finish(writer, {"frames": self.frames, "duration_s": self.frames / self.fs,
                                  "file": str(writer.path) if writer else None})

    def _wait_until(self, t: float) -> bool:
        """Sleep until perf_counter() reaches ``t``; False if stopped first."""
        while True:
            remaining = t - time.perf_counter()
            if remaining <= 0:
                return True
            if self._stop.wait(min(remaining, 0.05) if remaining > 0.002 else 0):
                return False

    def _run_protocol(self, writer, protocol: Protocol, dac_channels, wave) -> None:
        dev = self.device
        n = protocol.n_samples(self.fs)
        dur = n / self.fs
        stim = protocol.stim_times(self.fs) + self.rig.dac_latency_s
        done = 0
        try:
            for i in range(protocol.n_sweeps):
                if self._stop.is_set():
                    break
                dev.arm_sweep(self._adc, self.fs, n, dac_channels, wave, protocol.external_trigger)
                if not protocol.external_trigger and not self._wait_until(self._t_start + i * protocol.sweep_interval_s):
                    break
                t_trig = time.perf_counter()
                dev.trigger_sweep()
                if not self._wait_until(t_trig + dur):
                    break
                deadline = None if protocol.external_trigger else t_trig + dur + 5.0
                while not dev.sweep_ready():
                    if self._stop.wait(0.002):
                        break
                    if deadline is not None and time.perf_counter() > deadline:
                        raise DeviceError("The sweep did not complete: no data arrived from the interface.")
                if self._stop.is_set():
                    break
                raw = dev.read_sweep()
                start_s = (time.perf_counter() - dur if protocol.external_trigger else t_trig) - self._t_start
                if writer is not None:
                    writer.add_sweep(raw, start_s)
                    self._drain_notes(writer)
                done = i + 1
                self.on_sweep(SweepData(i, protocol.n_sweeps, start_s, self._scaled(raw), stim))
        except Exception as exc:
            self.last_error = str(exc)
        finally:
            self._finish(writer, {"sweeps": done, "requested": protocol.n_sweeps,
                                  "file": str(writer.path) if writer else None})
