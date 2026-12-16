"""CED 1401 back-end (Micro1401 and Power1401 families).

Talks to the interface through CED's Use1401 library (the same DLL that Spike2,
Signal and WinWCP use) and the standard 1401 commands ADCMEM and MEMDAC, as
documented in CED's "1401 family programmer reference".

How timing is guaranteed
------------------------
* The ADC is clocked by the 1401's crystal (ADCMEM); one channel is converted
  per clock tick, so channel k of a frame is sampled k ticks after channel 0.
  That skew is recorded in every file.
* Stimulus waveforms are played by MEMDAC at exactly the per-channel sample
  rate, from the same crystal.
* Both are armed waiting for a trigger (clock option "T") and started by one
  pulse on the 1401's internal events E3 (DAC) and E4 (ADC), sent with
  EVENT,I. The PC plays no part in timing once that pulse has been sent.
* For an external trigger the front-panel Trigger input is routed to E3 and E4
  instead (EVENT,T).

What must be installed
----------------------
CED's "1401 Windows installer" (winsupp.exe, free from ced.co.uk) with its
option for programmers, which provides the 64-bit Use1401 DLL and the standard
command files (ADCMEM.AR?, MEMDAC.AR?). Spike2 alone installs neither a 64-bit
DLL nor ADCMEM.
"""
from __future__ import annotations

import ctypes
import math
import os
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from ..config import CEDConfig
from .base import AcquisitionDevice, DeviceError, DeviceInfo, volts_to_counts

CLOCK_HZ = {"C": 1e6, "H": 4e6, "T": 10e6}
TYPE_NAMES = {0: "1401 (standard)", 1: "1401plus", 2: "micro1401", 3: "Power1401", 4: "Micro1401 mk II",
              5: "Power1401 mk II", 6: "Micro1401-3", 7: "Power1401-3"}
# Multi-channel ADCMEM limits from the programmer reference, in Hz (all channels together).
MAX_AGGREGATE_HZ = {2: 333e3, 3: 400e3, 4: 500e3, 5: 1e6, 6: 500e3, 7: 1e6}
E3_DAC, E4_ADC = 8, 16  # event bit values used by the EVENT command
ESZWORDS = 1
DLL_NAMES = ("Use1464.dll", "Use1401.dll", "Use1432.dll")
ERR_TEXT = {
    255: "unknown command (is its command file loaded?)",
    254: "error in the command's argument list",
    253: "run-time error reported by the command",
    252: "bad numeric expression",
    249: "command too long",
    247: "memory reference outside the 1401 user area",
    31: "clock or ADC interrupt overrun: sampling too fast",
}


# ---- clock arithmetic ---------------------------------------------------------
def factor_pair(n: int, lo: int = 2, hi: int = 65535) -> tuple[int, int] | None:
    """(pre, cnt) with pre * cnt == n and both within the 1401's 16-bit divider range."""
    if n < lo * lo:
        return None
    for pre in range(lo, int(math.isqrt(n)) + 1):
        if n % pre == 0 and n // pre <= hi:
            return pre, n // pre
    return None


def plan_clock(rate_hz: float, n_adc: int, clock_hz: float) -> tuple[int, tuple[int, int], tuple[int, int]]:
    """Dividers for a per-channel rate.

    The ADC ticks ``n_adc`` times per frame; the DAC once per frame. Returns
    (ADC divide-down, ADC (pre, cnt), DAC (pre, cnt)); the realised per-channel
    rate is ``clock_hz / (divide * n_adc)``.
    """
    if rate_hz <= 0 or n_adc < 1:
        raise DeviceError("Sample rate and channel count must be positive.")
    n0 = max(4, int(round(clock_hz / (rate_hz * n_adc))))
    for d in range(0, 5000):
        for n in (n0 + d, n0 - d):
            if n < 4:
                continue
            adc, dac = factor_pair(n), factor_pair(n * n_adc)
            if adc and dac:
                return n, adc, dac
    raise DeviceError(f"No clock setting gives {rate_hz:g} Hz on {n_adc} channels.")


# ---- library binding ------------------------------------------------------------
def find_use1401_dll(cfg: CEDConfig | None = None) -> list[Path | str]:
    """Places to look for the Use1401 library, most specific first."""
    if cfg is not None and cfg.dll_path:
        return [Path(cfg.dll_path)]
    found: list[Path | str] = []
    roots = [os.environ.get("1401DIR", ""), r"C:\1401", os.path.expandvars(r"%ProgramFiles%\CED"),
             os.path.expandvars(r"%ProgramFiles(x86)%\CED")]
    for root in roots:
        if root and Path(root).is_dir():
            for pattern in ("use14*.dll", "*/use14*.dll", "*/*/use14*.dll"):
                found.extend(sorted(Path(root).glob(pattern)))
    found.extend(DLL_NAMES)  # bare names: the normal Windows search path (System32 etc.)
    return found


class Use1401:
    """Thin ctypes wrapper around the functions this program needs."""

    def __init__(self, cfg: CEDConfig | None = None):
        self.path, self.lib = self._load(cfg)
        self._declare()

    @staticmethod
    def _load(cfg: CEDConfig | None):
        if os.name != "nt":
            raise DeviceError("The CED 1401 back-end needs Windows.")
        wrong_bits, tried = [], []
        for cand in find_use1401_dll(cfg):
            tried.append(str(cand))
            try:
                return str(cand), ctypes.WinDLL(str(cand))
            except OSError as exc:
                if getattr(exc, "winerror", None) == 193:  # 32-bit DLL in a 64-bit process
                    wrong_bits.append(str(cand))
        msg = ["CED's Use1401 library could not be loaded."]
        if wrong_bits:
            msg.append("Found only 32-bit copies, which 64-bit Python cannot use: " + ", ".join(wrong_bits) + ".")
        msg.append("Install CED's '1401 Windows installer' (winsupp.exe from ced.co.uk) and tick its option for "
                   "programmers (C/C++/Python), then, if needed, give the full path of the 64-bit DLL in "
                   "Rig settings > CED 1401 > Use1401 library.")
        msg.append("Looked for: " + ", ".join(tried) + ".")
        raise DeviceError(" ".join(msg))

    def _declare(self) -> None:
        L, s, us, ui = self.lib, ctypes.c_short, ctypes.c_ushort, ctypes.c_uint
        cp, vp = ctypes.c_char_p, ctypes.c_void_p
        sig = {
            "U14Open1401": (s, [s]), "U14Close1401": (s, [s]), "U14Reset1401": (s, [s]),
            "U14TypeOf1401": (s, [s]), "U14KillIO1401": (s, [s]),
            "U14SendString": (s, [s, cp]),
            "U14LongsFrom1401": (s, [s, ctypes.POINTER(ctypes.c_long), s]),
            "U14Ld": (ui, [s, cp, cp]),
            "U14ToHost": (s, [s, vp, ui, ui, s]), "U14To1401": (s, [s, vp, ui, ui, s]),
            "U14GetErrorString": (None, [s, cp, us]),
            "U14GetUserMemorySize": (s, [s, ctypes.POINTER(ui)]),
            "U14DriverVersion": (ctypes.c_int, [s]), "U14MonitorRev": (ctypes.c_int, [s]),
            "U14WorkingSet": (s, [ui, ui]),
        }
        for name, (res, args) in sig.items():
            fn = getattr(L, name)
            fn.restype, fn.argtypes = res, args

    # -- helpers --
    def error_string(self, code: int) -> str:
        # The 64-bit library writes wide (UTF-16) characters, older ones single bytes, and the
        # length is counted in characters: the buffer has room for either.
        max_chars = 255
        buf = ctypes.create_string_buffer(2 * (max_chars + 1))
        self.lib.U14GetErrorString(code, buf, max_chars)
        raw = buf.raw
        if raw[0] and not raw[1]:
            text = raw.decode("utf-16-le", "replace").split("\0", 1)[0]
        else:
            text = raw.split(b"\0", 1)[0].decode("latin-1", "replace")
        text = "; ".join(part.strip() for part in text.splitlines() if part.strip())
        return text or f"error {code}"

    def _check(self, code: int, what: str) -> int:
        if code < 0:
            raise DeviceError(f"1401: {what} failed: {self.error_string(code)} (code {code}).")
        return code

    # -- API used by the device --
    def open(self, unit: int) -> int:
        self.lib.U14WorkingSet(800, 8000)  # room to lock transfer buffers; harmless if refused
        h = self.lib.U14Open1401(unit)
        if h < 0:
            raise DeviceError(f"Could not open the CED 1401: {self.error_string(h)} (code {h}). Check that it is "
                              "switched on, connected by USB, and not in use by Spike2, Signal, WinWCP or another "
                              "NMJ Recorder window (the 1401 gives the same message when it is in use).")
        return h

    def close(self, h: int) -> None:
        self.lib.U14Close1401(h)

    def reset(self, h: int) -> None:
        self._check(self.lib.U14Reset1401(h), "reset")

    def type_of(self, h: int) -> int:
        return int(self.lib.U14TypeOf1401(h))

    def send(self, h: int, text: str) -> None:
        self._check(self.lib.U14SendString(h, text.encode("ascii")), f"sending '{text}'")

    def longs(self, h: int, n: int = 4) -> list[int]:
        buf = (ctypes.c_long * n)()
        got = self._check(self.lib.U14LongsFrom1401(h, buf, n), "reading a reply")
        return [int(buf[i]) for i in range(got)]

    def load(self, h: int, directory: str, names: str) -> None:
        r = int(self.lib.U14Ld(h, directory.encode("mbcs"), names.encode("ascii")))
        if r:
            index, code = r >> 16, ctypes.c_short(r & 0xFFFF).value
            name = names.split(",")[index] if index < len(names.split(",")) else "?"
            raise DeviceError(
                f"Could not load the 1401 command '{name}': {self.error_string(code)} (code {code}). The standard "
                "command files (ADCMEM, MEMDAC) come with CED's '1401 Windows installer'; set their folder in "
                "Rig settings > CED 1401 > Command folder if they are not in C:\\1401.")

    def to_host(self, h: int, array: np.ndarray, addr: int) -> None:
        self._check(self.lib.U14ToHost(h, array.ctypes.data, array.nbytes, addr, ESZWORDS),
                    "reading data (the 1401 reported an error; if sampling fast, an ADC overrun)")

    def to_1401(self, h: int, array: np.ndarray, addr: int) -> None:
        self._check(self.lib.U14To1401(h, array.ctypes.data, array.nbytes, addr, ESZWORDS), "sending data")

    def memory(self, h: int) -> int:
        size = ctypes.c_uint(0)
        self._check(self.lib.U14GetUserMemorySize(h, ctypes.byref(size)), "reading the memory size")
        return int(size.value)

    def versions(self, h: int) -> dict:
        drv = int(self.lib.U14DriverVersion(h))
        return {"driver": f"{drv >> 16}.{drv & 0xFFFF}", "monitor_rev": int(self.lib.U14MonitorRev(h)),
                "library": self.path}


# ---- the device ----------------------------------------------------------------------
class CED1401Device(AcquisitionDevice):
    def __init__(self, cfg: CEDConfig | None = None, lib=None):
        self.cfg = cfg or CEDConfig()
        self.lib = lib  # injected in tests; otherwise created on open()
        self.h: int | None = None
        self.overruns = 0
        self._mode = "idle"
        self._sweep_key = None
        self._dacs_used: set[int] = set()
        if self.cfg.clock not in CLOCK_HZ:
            raise DeviceError(f"Unknown 1401 clock source '{self.cfg.clock}' (use C, H or T).")
        self._clock_hz = CLOCK_HZ[self.cfg.clock]
        self.info = DeviceInfo("CED 1401 (not connected)", "ced1401", 0, 0, 5.0, 5.0, 0.0)

    # -- low-level conversation --
    def _cmd(self, text: str) -> None:
        self.lib.send(self.h, text)

    def _query(self, text: str, n: int = 1) -> list[int]:
        self.lib.send(self.h, text)
        reply = self.lib.longs(self.h, max(n, 2))
        if len(reply) < n:
            raise DeviceError(f"1401: no reply to '{text}'.")
        return reply

    def _check(self, context: str = "") -> None:
        code, qual = (self._query("ERR;", 2) + [0, 0])[:2]
        if code:
            text = ERR_TEXT.get(code, "unexpected interrupt or hardware error" if code < 31 else "error")
            where = f" while {context}" if context else ""
            raise DeviceError(f"1401 error {code},{qual}{where}: {text}.")

    def _optional(self, text: str, default: int) -> int:
        """A one-value query that may not exist in this 1401; never raises for that."""
        self.lib.send(self.h, text + "ERR;")
        first = self.lib.longs(self.h, 4)
        if len(first) != 1:  # only the ERR reply came back: the command failed
            return default
        err = self.lib.longs(self.h, 4)
        return first[0] if err and err[0] == 0 else default

    def _require_idle(self) -> None:
        if self.h is None:
            raise DeviceError("The CED 1401 is not open.")
        if self._mode != "idle":
            raise DeviceError("The 1401 is already acquiring.")

    # -- life cycle --
    def open(self) -> None:
        if self.h is not None:
            return
        if self.lib is None:
            self.lib = Use1401(self.cfg)
        self.h = self.lib.open(self.cfg.unit)
        try:
            kind = self.lib.type_of(self.h)
            if kind in (0, 1):
                raise DeviceError("The original 1401 and 1401plus are not supported (16-bit Micro/Power1401 needed).")
            self.lib.load(self.h, self.cfg.command_dir, "ADCMEM,MEMDAC")
            self._cmd("CLEAR;")
            self._check("initialising")
            adc_mv = self._optional("GAIN,M,0;", 5000)
            dac_mv = self._optional("DGAIN,M,0;", adc_mv)
            n_adc = self._optional("INFO,S,21;", 0) or (8 if kind in (3, 5, 7) else 4)
            n_dac = self._optional("INFO,S,22;", 0) or (4 if kind in (3, 5, 7) else 2)
            serial = self._optional("INFO,S,27;", 0)
            if self.cfg.clock == "T" and kind == 2:
                raise DeviceError("The 10 MHz clock (T) does not exist in the original micro1401; use H.")
            name = TYPE_NAMES.get(kind, f"1401 (type code {kind})")
            self.info = DeviceInfo(
                name=f"CED {name}", model="ced1401", n_adc=n_adc, n_dac=n_dac, adc_range_v=adc_mv / 1000.0,
                dac_range_v=dac_mv / 1000.0, max_aggregate_rate_hz=MAX_AGGREGATE_HZ.get(kind, 333e3),
                memory_bytes=self.lib.memory(self.h), serial=str(serial or ""),
                details={"type_code": kind, **self.lib.versions(self.h)})
        except Exception:
            self.lib.close(self.h)
            self.h = None
            raise

    def close(self) -> None:
        if self.h is None:
            return
        try:
            self.stop()
        finally:
            self.lib.close(self.h)
            self.h = None

    # -- rates --
    def actual_rate(self, rate_hz: float, n_channels: int) -> float:
        n, _, _ = plan_clock(rate_hz, n_channels, self._clock_hz)
        return self._clock_hz / (n * n_channels)

    def actual_skew(self, rate_hz: float, n_channels: int) -> float:
        return 1.0 / (self.actual_rate(rate_hz, n_channels) * n_channels)

    def _dac_counts(self, dac_channels, dac_wave) -> np.ndarray | None:
        if dac_wave is None or len(dac_channels) == 0:
            return None
        wave = np.atleast_2d(np.asarray(dac_wave))
        if wave.shape[1] != len(dac_channels):
            raise DeviceError("DAC waveform does not have one column per DAC channel.")
        if wave.size % 2:
            raise DeviceError("The 1401 needs an even number of DAC points.")
        if np.abs(wave).max(initial=0.0) > self.info.dac_range_v:
            raise DeviceError(f"The stimulus waveform exceeds the DAC range of +/-{self.info.dac_range_v:g} V.")
        self._dacs_used.update(int(c) for c in dac_channels)
        return np.ascontiguousarray(volts_to_counts(wave, self.info.dac_range_v))

    @staticmethod
    def _list(numbers: Sequence[int]) -> str:
        return " ".join(str(int(x)) for x in numbers)

    # -- continuous --
    def start_continuous(self, adc_channels, rate_hz, dac_channels=(), dac_wave=None) -> float:
        self._require_idle()
        nch = len(adc_channels)
        n, (pa, ca), (pd, cd) = plan_clock(rate_hz, nch, self._clock_hz)
        fs = self._clock_hz / (n * nch)
        frame_bytes = 2 * nch
        counts = self._dac_counts(dac_channels, dac_wave)
        dac_bytes = counts.nbytes if counts is not None else 0
        frames = int(min(4.0 * fs, (self.info.memory_bytes - dac_bytes - 1024) // frame_bytes))
        frames -= frames % 2
        if frames < 0.25 * fs:
            raise DeviceError("Not enough 1401 memory for this sample rate and stimulus.")
        ring = frames * frame_bytes
        clk = self.cfg.clock
        self._cmd("CLEAR;")
        if counts is not None:
            self.lib.to_1401(self.h, counts, ring)
            both = E3_DAC | E4_ADC
            self._cmd(f"EVENT,D,{both};EVENT,M,128;")
            self._cmd(f"MEMDAC,I,2,{ring},{dac_bytes},{self._list(dac_channels)},0,{clk}T,{pd},{cd};")
            self._cmd(f"ADCMEM,I,2,0,{ring},{self._list(adc_channels)},0,{clk}T,{pa},{ca};")
            self._check("starting continuous sampling with stimulation")
            self._cmd(f"EVENT,I,{both};")
        else:
            self._cmd(f"ADCMEM,I,2,0,{ring},{self._list(adc_channels)},0,{clk},{pa},{ca};")
            self._check("starting continuous sampling")
        self._ring, self._rd, self._nch = ring, 0, nch
        self._byte_rate = fs * frame_bytes
        self._t_read = time.perf_counter()
        self.overruns = 0
        self._sweep_key = None
        self._mode = "continuous"
        return fs

    def read_available(self) -> np.ndarray:
        if self._mode != "continuous":
            raise DeviceError("Continuous sampling is not running.")
        frame_bytes = 2 * self._nch
        pos = self._query("ADCMEM,P;")[0]
        now = time.perf_counter()
        pos -= pos % frame_bytes
        empty = np.empty((0, self._nch), dtype=np.int16)
        if (now - self._t_read) * self._byte_rate >= 0.95 * self._ring:
            self.overruns += 1  # the ring wrapped before we read it: resynchronise
            self._rd, self._t_read = pos % self._ring, now
            return empty
        if pos == self._rd:
            return empty
        segments = [(self._rd, pos)] if pos > self._rd else [(self._rd, self._ring), (0, pos)]
        out = np.empty(sum(b - a for a, b in segments) // 2, dtype=np.int16)
        o = 0
        for a, b in segments:
            if b > a:
                self.lib.to_host(self.h, out[o:o + (b - a) // 2], a)
                o += (b - a) // 2
        self._rd, self._t_read = pos % self._ring, now
        return out.reshape(-1, self._nch)

    # -- sweeps --
    def arm_sweep(self, adc_channels, rate_hz, n_samples, dac_channels=(), dac_wave=None,
                  external_trigger=False) -> float:
        self._require_idle()
        nch = len(adc_channels)
        n, (pa, ca), (pd, cd) = plan_clock(rate_hz, nch, self._clock_hz)
        fs = self._clock_hz / (n * nch)
        adc_bytes = int(n_samples) * nch * 2
        if (n_samples * nch) % 2:
            raise DeviceError("The 1401 needs an even number of ADC points per sweep.")
        counts = self._dac_counts(dac_channels, dac_wave)
        if counts is not None and len(counts) != n_samples:
            raise DeviceError("DAC waveform length must equal the sweep length.")
        dac_st = adc_bytes + (-adc_bytes % 4)
        dac_bytes = counts.nbytes if counts is not None else 0
        if dac_st + dac_bytes > self.info.memory_bytes:
            raise DeviceError("The sweep does not fit in the 1401's memory; shorten it or lower the sample rate.")
        clk = self.cfg.clock
        mask = E4_ADC | (E3_DAC if counts is not None else 0)
        key = (tuple(adc_channels), n, int(n_samples), tuple(dac_channels), bool(external_trigger),
               hash(counts.tobytes()) if counts is not None else None)
        if key != self._sweep_key:  # first sweep of a series: set up triggering and upload the stimulus
            self._cmd("CLEAR;")
            if external_trigger:
                polarity = 63 & ~mask if self.cfg.ext_trigger_rising else 63
                self._cmd(f"EVENT,P,{polarity};EVENT,T,{mask};")
            else:
                self._cmd(f"EVENT,D,{mask};EVENT,M,128;")
            if counts is not None:
                self.lib.to_1401(self.h, counts, dac_st)
            self._check("preparing the sweep")
            self._sweep_key = key
        if counts is not None:
            self._cmd(f"MEMDAC,I,2,{dac_st},{dac_bytes},{self._list(dac_channels)},1,{clk}T,{pd},{cd};")
        self._cmd(f"ADCMEM,I,2,0,{adc_bytes},{self._list(adc_channels)},1,{clk}T,{pa},{ca};")
        self._check("arming the sweep")
        self._sweep = (int(n_samples), nch, mask, bool(external_trigger))
        self._mode = "sweep"
        return fs

    def trigger_sweep(self) -> None:
        if self._mode != "sweep":
            raise DeviceError("No sweep is armed.")
        _, _, mask, external = self._sweep
        if not external:
            self._cmd(f"EVENT,I,{mask};")

    def sweep_ready(self) -> bool:
        if self._mode != "sweep":
            return False
        status = self._query("ADCMEM,?;")[0]
        if status == -1:  # finished, but the 1401 could not keep up
            self.overruns += 1
            return True
        return status == 0

    def read_sweep(self) -> np.ndarray:
        if self._mode != "sweep":
            raise DeviceError("No sweep data available.")
        n, nch, _, _ = self._sweep
        out = np.empty(n * nch, dtype=np.int16)
        self.lib.to_host(self.h, out, 0)
        self._mode = "idle"
        return out.reshape(n, nch)

    # -- misc --
    def stop(self) -> None:
        if self.h is None:
            return
        self._mode = "idle"
        self._sweep_key = None
        self._cmd("ADCMEM,K;MEMDAC,K;")
        if self._dacs_used:
            dacs = sorted(self._dacs_used)
            self._cmd(f"DAC,{self._list(dacs)},{self._list([0] * len(dacs))};")
        self._query("ERR;", 2)  # wait for the kills to be processed and clear any pending error

    def set_dac(self, channel: int, volts: float) -> None:
        self._require_idle()
        self._dacs_used.add(int(channel))
        self._cmd(f"DAC,{int(channel)},{int(volts_to_counts(np.array([volts]), self.info.dac_range_v)[0])};")
        self._check("setting a DAC")

    def read_adc(self, channel: int) -> float:
        self._require_idle()
        return self._query(f"ADC,{int(channel)};")[0] * self.info.adc_range_v / 32768.0
