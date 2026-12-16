"""Recording files (HDF5).

One file per recording. Raw ADC counts are stored loss-free as int16 together
with everything needed to turn them into physical units, so nothing about the
acquisition has to be remembered separately.

Layout::

    /                 attrs: format, version, mode ("continuous" | "episodic"),
                             sample_rate_hz, adc_range_v, created, software,
                             rig_json, protocol_json, meta_json, device_json
    /raw              int16  [frames, channels]            (continuous)
                      int16  [sweeps, frames, channels]    (episodic)
    /channels         attrs per channel i: name_i, units_i, role_i, adc_i,
                             scale_i (units per count), offset_i, time_offset_s_i
    /sweep_start_s    float64 [sweeps]   host clock, seconds from recording start
    /stim             attrs: output names; datasets: pulse onset times (s) per
                      output, within the sweep (episodic) or within one stimulus
                      period (continuous, attr period_s). Nerve stimuli and
                      current test pulses are separate outputs; which is which
                      is in rig_json (an analogue output in nA = current pulses)
    /dac_wave         float32 [frames, dacs]  the command waveform, volts
    /notes            text notes with their time (s from recording start)
    /analysis/<name>  result tables written by the analysis (one dataset per column)

Readable from MATLAB with h5read/h5readatt (see matlab/nmjrec_load.m).
"""
from __future__ import annotations

import datetime as _dt
import json
from dataclasses import asdict
from pathlib import Path

import h5py
import numpy as np

from . import __version__
from .config import ChannelConfig, is_current_command

FORMAT = "nmjrec"
VERSION = 1
_COMPRESSION = dict(compression="gzip", compression_opts=1, shuffle=True)


class RecordingWriter:
    """Incremental writer used during acquisition."""

    def __init__(self, path: Path | str, mode: str, fs: float, channels: list[ChannelConfig],
                 adc_range_v: float, *, n_samples: int | None = None, channel_skew_s: float = 0.0,
                 rig: dict | None = None, protocol: dict | None = None, meta: dict | None = None,
                 device: dict | None = None):
        if mode not in ("continuous", "episodic"):
            raise ValueError("mode must be 'continuous' or 'episodic'")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.mode = mode
        self.fs = float(fs)
        self.n_channels = len(channels)
        self._f = h5py.File(self.path, "w-")  # never overwrite a recording
        f = self._f
        f.attrs["format"] = FORMAT
        f.attrs["version"] = VERSION
        f.attrs["mode"] = mode
        f.attrs["sample_rate_hz"] = self.fs
        f.attrs["adc_range_v"] = float(adc_range_v)
        f.attrs["created"] = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
        f.attrs["software"] = f"nmjrec {__version__}"
        f.attrs["rig_json"] = json.dumps(rig or {})
        f.attrs["protocol_json"] = json.dumps(protocol or {})
        f.attrs["meta_json"] = json.dumps(meta or {})
        f.attrs["device_json"] = json.dumps(device or {})

        g = f.create_group("channels")
        g.attrs["count"] = self.n_channels
        for i, c in enumerate(channels):
            g.attrs[f"name_{i}"] = c.name
            g.attrs[f"units_{i}"] = c.units
            g.attrs[f"role_{i}"] = c.role
            g.attrs[f"adc_{i}"] = c.adc
            g.attrs[f"scale_{i}"] = c.units_per_count(adc_range_v)
            g.attrs[f"offset_{i}"] = c.offset
            g.attrs[f"time_offset_s_{i}"] = i * channel_skew_s

        chunk = max(1024, int(self.fs))
        if mode == "continuous":
            self._raw = f.create_dataset("raw", shape=(0, self.n_channels), maxshape=(None, self.n_channels),
                                         dtype="i2", chunks=(chunk, self.n_channels), **_COMPRESSION)
        else:
            if not n_samples:
                raise ValueError("episodic recordings need n_samples")
            self.n_samples = int(n_samples)
            self._raw = f.create_dataset("raw", shape=(0, self.n_samples, self.n_channels),
                                         maxshape=(None, self.n_samples, self.n_channels), dtype="i2",
                                         chunks=(1, self.n_samples, self.n_channels), **_COMPRESSION)
            self._starts = f.create_dataset("sweep_start_s", shape=(0,), maxshape=(None,), dtype="f8")
        self._notes_t = f.create_dataset("notes/time_s", shape=(0,), maxshape=(None,), dtype="f8")
        self._notes_txt = f.create_dataset("notes/text", shape=(0,), maxshape=(None,),
                                           dtype=h5py.string_dtype("utf-8"))
        self._since_flush = 0
        self.frames_written = 0
        self.sweeps_written = 0

    # ---- data ---------------------------------------------------------
    def append(self, raw: np.ndarray) -> None:
        """Add gap-free frames, int16 [n, channels]."""
        n = len(raw)
        if n == 0:
            return
        self._raw.resize(self.frames_written + n, axis=0)
        self._raw[self.frames_written:] = raw
        self.frames_written += n
        self._maybe_flush(n)

    def add_sweep(self, raw: np.ndarray, start_s: float) -> None:
        """Add one sweep, int16 [n_samples, channels], with its start time."""
        if raw.shape != (self.n_samples, self.n_channels):
            raise ValueError(f"sweep shape {raw.shape} != {(self.n_samples, self.n_channels)}")
        i = self.sweeps_written
        self._raw.resize(i + 1, axis=0)
        self._raw[i] = raw
        self._starts.resize(i + 1, axis=0)
        self._starts[i] = start_s
        self.sweeps_written += 1
        self._f.flush()

    def set_stimulus(self, times_s: dict[str, np.ndarray], dac_channels: list[int], dac_wave: np.ndarray | None,
                     period_s: float | None = None, latency_s: float = 0.0) -> None:
        g = self._f.require_group("stim")
        g.attrs["outputs"] = json.dumps(list(times_s))
        g.attrs["latency_s"] = float(latency_s)
        if period_s is not None:
            g.attrs["period_s"] = float(period_s)
        for i, (_, t) in enumerate(times_s.items()):
            g.create_dataset(f"times_s_{i}", data=np.asarray(t, dtype="f8"))
        if dac_wave is not None and dac_wave.size:
            d = self._f.create_dataset("dac_wave", data=np.asarray(dac_wave, dtype="f4"), **_COMPRESSION)
            d.attrs["dac_channels"] = np.asarray(dac_channels, dtype="i4")

    def add_note(self, time_s: float, text: str) -> None:
        n = len(self._notes_t)
        self._notes_t.resize(n + 1, axis=0)
        self._notes_txt.resize(n + 1, axis=0)
        self._notes_t[n] = time_s
        self._notes_txt[n] = text
        self._f.flush()

    def _maybe_flush(self, n: int) -> None:
        self._since_flush += n
        if self._since_flush >= 2 * self.fs:  # at most ~2 s of data at risk
            self._f.flush()
            self._since_flush = 0

    def close(self) -> None:
        if self._f:
            self._f.attrs["closed_cleanly"] = True
            self._f.close()
            self._f = None


class Recording:
    """Read access to a recording file, in physical units."""

    def __init__(self, path: Path | str, writable: bool = False):
        self.path = Path(path)
        self._f = h5py.File(self.path, "r+" if writable else "r")
        f = self._f
        if f.attrs.get("format") != FORMAT:
            raise ValueError(f"{self.path.name} is not an NMJ Recorder file")
        self.mode: str = f.attrs["mode"]
        self.fs: float = float(f.attrs["sample_rate_hz"])
        self.adc_range_v: float = float(f.attrs["adc_range_v"])
        self.created: str = f.attrs.get("created", "")
        self.rig: dict = json.loads(f.attrs.get("rig_json", "{}"))
        self.protocol: dict = json.loads(f.attrs.get("protocol_json", "{}"))
        self.meta: dict = json.loads(f.attrs.get("meta_json", "{}"))
        g = f["channels"]
        n = int(g.attrs["count"])
        self.channels = [dict(name=g.attrs[f"name_{i}"], units=g.attrs[f"units_{i}"], role=g.attrs[f"role_{i}"],
                              adc=int(g.attrs[f"adc_{i}"]), scale=float(g.attrs[f"scale_{i}"]),
                              offset=float(g.attrs[f"offset_{i}"]),
                              time_offset_s=float(g.attrs[f"time_offset_s_{i}"])) for i in range(n)]
        self._raw = f["raw"]

    # ---- shape ----------------------------------------------------------
    @property
    def raw(self):
        """The stored ADC counts: int16 [frames, channels], or [sweeps, frames, channels] when episodic."""
        return self._raw

    @property
    def n_sweeps(self) -> int:
        return self._raw.shape[0] if self.mode == "episodic" else 1

    @property
    def n_samples(self) -> int:
        return self._raw.shape[1] if self.mode == "episodic" else self._raw.shape[0]

    @property
    def duration_s(self) -> float:
        return self.n_samples / self.fs

    def channel_index(self, role_or_name: str) -> int:
        for i, c in enumerate(self.channels):
            if c["role"] == role_or_name or c["name"] == role_or_name:
                return i
        raise KeyError(role_or_name)

    # ---- data -------------------------------------------------------------
    def read(self, channel: int | str = "vm", start: int = 0, stop: int | None = None,
             sweep: int | None = None) -> np.ndarray:
        """Samples of one channel in physical units (float64)."""
        ch = channel if isinstance(channel, int) else self.channel_index(channel)
        c = self.channels[ch]
        if self.mode == "episodic":
            raw = self._raw[0 if sweep is None else sweep, start:stop, ch]
        else:
            raw = self._raw[start:stop, ch]
        return raw.astype(np.float64) * c["scale"] - c["offset"]

    def read_sweeps(self, channel: int | str = "vm") -> np.ndarray:
        """All sweeps of one channel, [sweeps, samples], physical units."""
        ch = channel if isinstance(channel, int) else self.channel_index(channel)
        c = self.channels[ch]
        return self._raw[:, :, ch].astype(np.float64) * c["scale"] - c["offset"]

    def time(self, channel: int | str = 0, start: int = 0, stop: int | None = None) -> np.ndarray:
        ch = channel if isinstance(channel, int) else self.channel_index(channel)
        stop = self.n_samples if stop is None else stop
        return np.arange(start, stop) / self.fs + self.channels[ch]["time_offset_s"]

    @property
    def sweep_start_s(self) -> np.ndarray:
        return self._f["sweep_start_s"][:] if "sweep_start_s" in self._f else np.zeros(0)

    # ---- stimulus -----------------------------------------------------------
    def _output_index(self, output: int | str | None) -> int | None:
        """Position of an output among the stored pulse times; None = the nerve stimulator."""
        if isinstance(output, int):
            return output
        names = self.stim_outputs
        if isinstance(output, str):
            return names.index(output) if output in names else None
        current = {o.get("name") for o in self.rig.get("outputs", [])
                   if is_current_command(o.get("kind", ""), o.get("units", ""))}
        return next((i for i, name in enumerate(names) if name not in current), None)

    @property
    def current_output(self) -> str | None:
        """Name of the output that carried current test pulses in this recording, if any."""
        current = {o.get("name") for o in self.rig.get("outputs", [])
                   if is_current_command(o.get("kind", ""), o.get("units", ""))}
        return next((name for name in self.stim_outputs if name in current), None)

    def stim_times(self, output: int | str | None = None) -> np.ndarray:
        """Pulse onsets in seconds, corrected for the measured DAC latency.

        With no argument, the nerve stimuli (never the current test pulses,
        which are a different output: ask for those by name). Episodic: times
        within each sweep. Continuous: every onset in the whole recording (the
        period repeats exactly, on the ADC clock).
        """
        output = self._output_index(output) if "stim" in self._f else None
        if output is None or f"times_s_{output}" not in self._f["stim"]:
            return np.zeros(0)
        g = self._f["stim"]
        t = g[f"times_s_{output}"][:] + float(g.attrs.get("latency_s", 0.0))
        if self.mode == "continuous" and "period_s" in g.attrs:
            period = float(g.attrs["period_s"])
            k = np.arange(int(np.ceil(self.duration_s / period)))
            t = (k[:, None] * period + t[None, :]).ravel()
            t = t[t < self.duration_s]
        return t

    @property
    def stim_outputs(self) -> list[str]:
        return json.loads(self._f["stim"].attrs["outputs"]) if "stim" in self._f else []

    @property
    def notes(self) -> list[tuple[float, str]]:
        if "notes" not in self._f:
            return []
        txt = self._f["notes/text"].asstr()[:]
        return list(zip(self._f["notes/time_s"][:].tolist(), [str(s) for s in txt]))

    # ---- analysis tables ------------------------------------------------------
    def save_table(self, name: str, columns: dict[str, np.ndarray], attrs: dict | None = None) -> None:
        """Store an analysis result (needs ``writable=True``); replaces an older one."""
        g = self._f.require_group("analysis")
        if name in g:
            del g[name]
        t = g.create_group(name)
        for k, v in columns.items():
            v = np.asarray(v)
            # true/false as 0/1: HDF5 has no boolean type and other programs read h5py's substitute as text
            t.create_dataset(k, data=v.astype(np.uint8) if v.dtype == bool else v)
        for k, v in (attrs or {}).items():
            t.attrs[k] = json.dumps(v) if isinstance(v, (dict, list)) else v
        t.attrs["saved"] = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
        self._f.flush()

    def load_table(self, name: str) -> tuple[dict[str, np.ndarray], dict] | None:
        if "analysis" not in self._f or name not in self._f["analysis"]:
            return None
        t = self._f["analysis"][name]
        return {k: t[k][:] for k in t}, dict(t.attrs)

    def close(self) -> None:
        if self._f:
            self._f.close()
            self._f = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def next_recording_path(data_dir: Path | str, prefix: str, tag: str) -> Path:
    """``<data_dir>/<YYYY-MM-DD>/<prefix>_<tag>_<NNN>.h5`` with the next free number."""
    day = Path(data_dir) / _dt.date.today().isoformat()
    day.mkdir(parents=True, exist_ok=True)
    prefix = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in prefix.strip()) or "rec"
    n = 1
    while True:
        p = day / f"{prefix}_{tag}_{n:03d}.h5"
        if not p.exists():
            return p
        n += 1


def channel_dicts(channels: list[ChannelConfig]) -> list[dict]:
    return [asdict(c) for c in channels]
