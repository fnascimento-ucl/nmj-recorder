"""First-contact test for the CED 1401. Run it before the first experiment.

    python -m nmjrec.tools.ced_check                   inputs only: nothing is sent to any output
    python -m nmjrec.tools.ced_check --loopback 1 7    DAC 1 cabled to ADC 7: output check and DAC-to-ADC delay
    python -m nmjrec.tools.ced_check --loopback 1 7 --save      ... and store the delay in the rig settings

Each stage reports PASS, WARN or FAIL with the reason, and everything is also
written to a text file in the project folder (ced_check_<date>_<time>.txt), so a
failure can be diagnosed afterwards. Close Spike2, Signal and WinWCP first: only
one program can use the 1401 at a time.

Without --loopback no DAC output is touched, so it is safe to run with the
stimulators connected. With --loopback a 4 V step is played on the DAC you
name: use a spare DAC, or disconnect the stimulator from it first.
"""
from __future__ import annotations

import argparse
import struct
import sys
import time
from pathlib import Path

import numpy as np

from ..config import DEFAULT_CONFIG_PATH, RigConfig
from ..hardware.base import DeviceError
from ..hardware.ced1401 import CED1401Device, Use1401, find_use1401_dll
from .latency import measure_dac_latency

COMMAND_DIRS = (r"C:\1401", r"C:\1401\1401", r"C:\Spike7\1401", r"C:\Spike8\1401", r"C:\Spike9\1401",
                r"C:\Spike10\1401", r"C:\Signal7\1401", r"C:\Signal8\1401")


class Report:
    def __init__(self, log_path: Path | None):
        self.lines: list[str] = []
        self.log_path = log_path
        self.failed = self.warned = 0

    def say(self, text: str = "") -> None:
        print(text, flush=True)
        self.lines.append(text)

    def stage(self, title: str) -> None:
        self.say()
        self.say(f"== {title}")

    def ok(self, text: str) -> None:
        self.say(f"   PASS  {text}")

    def warn(self, text: str) -> None:
        self.warned += 1
        self.say(f"   WARN  {text}")

    def fail(self, text: str) -> None:
        self.failed += 1
        self.say(f"   FAIL  {text}")

    def info(self, text: str) -> None:
        self.say(f"         {text}")

    def write(self) -> None:
        if self.log_path is not None:
            self.log_path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")
            print(f"\nReport written to {self.log_path}")


def dll_bits(path: Path) -> str:
    """'64-bit', '32-bit' or '?' from the file's PE header."""
    try:
        with open(path, "rb") as f:
            head = f.read(4096)
        pe = struct.unpack_from("<I", head, 0x3C)[0]
        machine = struct.unpack_from("<H", head, pe + 4)[0]
    except (OSError, struct.error):
        return "?"
    return {0x8664: "64-bit", 0x014C: "32-bit", 0xAA64: "ARM64"}.get(machine, "?")


def command_files(folder: Path) -> list[str]:
    """Which of ADCMEM and MEMDAC have command files in this folder."""
    if not folder.is_dir():
        return []
    present = {p.stem.upper() for p in folder.iterdir() if p.suffix.upper().startswith(".AR")}
    return [name for name in ("ADCMEM", "MEMDAC") if name in present]


def check(rig: RigConfig, rep: Report, loopback: tuple[int, int] | None = None, seconds: float = 2.0,
          lib=None) -> float | None:
    """Run all stages. Returns the measured DAC latency in seconds, if it was measured.

    ``lib`` replaces CED's library (used by the tests, with an emulated 1401).
    """
    rep.stage("Python")
    bits = struct.calcsize("P") * 8
    rep.info(f"Python {sys.version.split()[0]}, {bits}-bit, at {sys.executable}")
    if bits != 64:
        rep.warn("This is 32-bit Python; a 32-bit Use1401 library will be needed.")

    rep.stage("Use1401 library")
    for cand in find_use1401_dll(rig.ced):
        if isinstance(cand, Path):
            rep.info(f"{cand}: {dll_bits(cand) if cand.exists() else 'not found'}")
    for extra in (Path(r"C:\Spike7\USE1432.dll"),):
        if extra.exists():
            rep.info(f"{extra}: {dll_bits(extra)} (belongs to Spike2; not usable from {bits}-bit Python)")
    if lib is None:
        try:
            lib = Use1401(rig.ced)
        except DeviceError as exc:
            rep.fail(str(exc))
            return None
    rep.ok(f"Loaded {getattr(lib, 'path', lib)}")

    rep.stage("Command files (ADCMEM, MEMDAC)")
    folders = [Path(rig.ced.command_dir)] if rig.ced.command_dir else [Path(p) for p in COMMAND_DIRS]
    complete = None
    for folder in folders:
        have = command_files(folder)
        if folder.is_dir():
            rep.info(f"{folder}: {', '.join(have) if have else 'neither'}")
        if len(have) == 2 and complete is None:
            complete = folder
    if complete is None:
        rep.warn("No folder with both ADCMEM and MEMDAC was found by this check. The library searches further "
                 "places itself, so the next stage is the real test.")
    else:
        rep.ok(f"Both commands are in {complete}")

    rep.stage("Connection")
    dev = CED1401Device(rig.ced, lib=lib)
    try:
        dev.open()
    except DeviceError as exc:
        rep.fail(str(exc))
        if complete is not None and not rig.ced.command_dir and "command" in str(exc):
            rep.info(f"Try setting Rig settings > CED 1401 > Command folder to {complete}")
        return None
    info = dev.info
    rep.ok(f"{info.name}" + (f", serial {info.serial}" if info.serial else ""))
    rep.info(f"Driver {info.details.get('driver')}, monitor revision {info.details.get('monitor_rev')}, "
             f"type code {info.details.get('type_code')}")
    rep.info(f"Memory for data: {info.memory_bytes / 1e6:.1f} MB")
    rep.info(f"ADC inputs: {info.n_adc}, range +/-{info.adc_range_v:g} V;  DAC outputs: {info.n_dac}, "
             f"range +/-{info.dac_range_v:g} V")
    if abs(info.adc_range_v - rig.adc_range_v) > 1e-6:
        rep.warn(f"The rig settings assume +/-{rig.adc_range_v:g} V ADC inputs but the 1401 reports "
                 f"+/-{info.adc_range_v:g} V. The program uses what the 1401 reports.")

    latency = None
    try:
        chans = rig.active_channels()
        adcs = [c.adc for c in chans]
        bad = [c.name for c in chans if c.adc >= info.n_adc]
        if bad:
            rep.fail(f"Channels on ADC inputs this 1401 does not have: {', '.join(bad)}")
            return None

        rep.stage("Inputs, single readings")
        for c in chans:
            v = dev.read_adc(c.adc)
            rep.info(f"ADC {c.adc}  {c.name:<10s} {v:+8.4f} V  =  {v / c.volts_per_unit - c.offset:+9.3f} {c.units}")
        rep.ok("Single ADC conversions work")

        rep.stage(f"Continuous sampling, {seconds:g} s at {rig.sample_rate_hz:g} Hz per channel")
        fs = dev.start_continuous(adcs, rig.sample_rate_hz)
        t0 = time.perf_counter()
        blocks = []
        while time.perf_counter() - t0 < seconds:
            time.sleep(0.02)
            blocks.append(dev.read_available())
        elapsed = time.perf_counter() - t0
        dev.stop()
        data = np.concatenate(blocks) if blocks else np.empty((0, len(adcs)), dtype=np.int16)
        rep.info(f"Rate set by the 1401 clock: {fs:.3f} Hz per channel; time between channels "
                 f"{dev.actual_skew(rig.sample_rate_hz, len(adcs)) * 1e6:.1f} us")
        measured = len(data) / elapsed
        rep.info(f"{len(data)} frames in {elapsed:.3f} s by the PC clock = {measured:.0f} Hz")
        if abs(measured - fs) > 0.05 * fs:
            rep.fail(f"The 1401 delivered {measured:.0f} Hz where {fs:.0f} Hz was set: the clock setting or the "
                     "data transfer is wrong. Do not record until this is understood.")
        else:
            rep.ok("Sample count agrees with the clock (the PC clock is only good to a few per cent here)")
        if dev.overruns:
            rep.fail(f"{dev.overruns} overrun(s): data were lost between the 1401 and the PC.")
        else:
            rep.ok("No overruns")
        for i, c in enumerate(chans):
            x = data[:, i].astype(float)
            if len(x) == 0:
                continue
            scale = c.units_per_count(info.adc_range_v)
            rep.info(f"{c.name:<10s} mean {x.mean() * scale - c.offset:+9.3f} {c.units}, "
                     f"SD {x.std() * scale:.4f} {c.units}, range {x.min() * scale - c.offset:+.3f} to "
                     f"{x.max() * scale - c.offset:+.3f} {c.units}")
            if np.mean(np.abs(x) >= 32700) > 0.01:
                rep.warn(f"{c.name} is at the limit of the ADC range for part of the time (input unconnected, "
                         "or the signal exceeds the range).")
            if x.std() == 0:
                rep.warn(f"{c.name} did not change by even one ADC count: is anything connected?")

        rep.stage("Triggered sweep (inputs only), 100 ms")
        n = int(round(0.1 * fs))
        n += n % 2
        dev.arm_sweep(adcs, rig.sample_rate_hz, n)
        t0 = time.perf_counter()
        dev.trigger_sweep()
        while not dev.sweep_ready():
            if time.perf_counter() - t0 > 3.0:
                raise DeviceError("The sweep did not finish within 3 s: the internal start pulse (EVENT,I) did not "
                                  "start the ADC.")
            time.sleep(0.002)
        took = time.perf_counter() - t0
        sweep = dev.read_sweep()
        dev.stop()
        if sweep.shape != (n, len(adcs)):
            rep.fail(f"Sweep has shape {sweep.shape}, expected {(n, len(adcs))}")
        elif dev.overruns:
            rep.fail("The 1401 reported that it could not keep up during the sweep.")
        else:
            rep.ok(f"{n} samples per channel returned {took * 1e3:.0f} ms after the start pulse")

        if loopback is not None:
            dac, adc = loopback
            rep.stage(f"Loop-back: DAC {dac} to ADC {adc}")
            if dac >= info.n_dac or adc >= info.n_adc:
                rep.fail("That DAC or ADC does not exist on this 1401.")
            else:
                latency = measure_dac_latency(dev, dac, adc, rig.sample_rate_hz)
                period = 1.0 / dev.actual_rate(rig.sample_rate_hz, len(adcs))
                rep.ok("The output step arrived at the input")
                rep.info(f"DAC-to-ADC delay: {latency * 1e6:+.1f} us = {latency / period:+.2f} sample periods at "
                         f"{rig.sample_rate_hz:g} Hz")
                rep.info("Stimulus times in every recording are corrected by this value once it is in the rig "
                         "settings (Rig settings > Inputs and outputs > DAC-to-ADC delay).")
                if abs(latency) > 3 * period:
                    rep.warn("More than three sample periods: unexpected. Check the cabling and repeat.")
    except DeviceError as exc:
        rep.fail(str(exc))
    finally:
        try:
            dev.close()
        except DeviceError as exc:
            rep.warn(f"Closing the 1401: {exc}")
    return latency


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nmjrec.tools.ced_check", description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", default=None, help="rig settings file (default: rig_config.json in the project)")
    parser.add_argument("--loopback", nargs=2, type=int, metavar=("DAC", "ADC"),
                        help="DAC output cabled to ADC input: checks outputs and measures the DAC-to-ADC delay")
    parser.add_argument("--save", action="store_true", help="store the measured delay in the rig settings")
    parser.add_argument("--seconds", type=float, default=2.0, help="length of the continuous test (default 2 s)")
    parser.add_argument("--no-log", action="store_true", help="do not write the report file")
    args = parser.parse_args(argv)

    config_path = Path(args.config) if args.config else DEFAULT_CONFIG_PATH
    rig = RigConfig.load(config_path)
    log = None if args.no_log else config_path.with_name(f"ced_check_{time.strftime('%Y%m%d_%H%M%S')}.txt")
    rep = Report(log)
    rep.say(f"NMJ Recorder: CED 1401 check, {time.strftime('%Y-%m-%d %H:%M:%S')}")
    rep.say(f"Rig settings: {config_path}{'' if config_path.exists() else ' (not found: using the defaults)'}")
    latency = check(rig, rep, tuple(args.loopback) if args.loopback else None, args.seconds)

    rep.stage("Result")
    if rep.failed:
        rep.say(f"   {rep.failed} stage(s) failed. Nothing should be recorded with this rig until they pass.")
    elif rep.warned:
        rep.say(f"   All stages passed, with {rep.warned} warning(s) to read above.")
    else:
        rep.say("   All stages passed.")
    if latency is not None and args.save and not rep.failed:
        rig.dac_latency_s = latency
        rig.device = "ced1401"
        rig.save(config_path)
        rep.say(f"   DAC-to-ADC delay of {latency * 1e6:+.1f} us saved to {config_path}")
    rep.write()
    return 1 if rep.failed else 0


if __name__ == "__main__":
    sys.exit(main())
