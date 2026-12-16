"""CED 1401 command logic, exercised against an emulated unit.

This checks the command strings, memory layout, ring-buffer reading and
triggering logic. It cannot prove behaviour of the real hardware: that is what
``python -m nmjrec.tools.ced_check`` is for, at the rig.
"""
import time
from collections import deque

import numpy as np
import pytest

from nmjrec.config import CEDConfig
from nmjrec.hardware.base import DeviceError
from nmjrec.hardware.ced1401 import CED1401Device, factor_pair, plan_clock


class Fake1401:
    """Enough of a Micro1401-3 to follow the conversation."""

    def __init__(self, memory=1 << 20, kind=6):
        self.kind, self.mem_bytes = kind, memory
        self.mem = np.zeros(memory // 2, dtype=np.int16)
        self.sent: list[str] = []
        self.replies: deque[list[int]] = deque()
        self.error = (0, 0)
        self.adc = None  # dict describing the running/armed ADCMEM
        self.counter = 0
        self.step_bytes = 0
        self.closed = False

    # -- library surface --
    def open(self, unit):
        return 0

    def close(self, h):
        self.closed = True

    def type_of(self, h):
        return self.kind

    def load(self, h, directory, names):
        self.loaded = (directory, names)

    def memory(self, h):
        return self.mem_bytes

    def versions(self, h):
        return {"driver": "2.81", "monitor_rev": 30, "library": "fake"}

    def longs(self, h, n=4):
        return self.replies.popleft() if self.replies else []

    def to_host(self, h, array, addr):
        array[:] = self.mem[addr // 2:addr // 2 + array.size]

    def to_1401(self, h, array, addr):
        flat = np.asarray(array).ravel()
        self.mem[addr // 2:addr // 2 + flat.size] = flat

    def send(self, h, text):
        assert text.endswith(";")
        for cmd in text[:-1].split(";"):
            self.sent.append(cmd)
            self._run(cmd)

    # -- command emulation --
    def _run(self, cmd):
        f = cmd.split(",")
        if cmd == "ERR":
            self.replies.append(list(self.error))
            self.error = (0, 0)
        elif cmd in ("GAIN,M,0", "DGAIN,M,0"):
            self.replies.append([5000])
        elif f[:2] == ["INFO", "S"]:
            self.replies.append([{"21": 4, "22": 2, "27": 4321}.get(f[2], 0)])
        elif f[0] == "ADCMEM" and f[1] == "I":
            triggered = f[7].endswith("T")
            self.adc = dict(st=int(f[3]), sz=int(f[4]), nch=len(f[5].split()), rpt=int(f[6]),
                            running=not triggered, pos=0, done=False)
        elif cmd == "ADCMEM,P":
            a = self.adc
            if a["running"] and a["rpt"] == 0:  # circular: "sample" step_bytes more, as a counter
                for _ in range(self.step_bytes // 2):
                    self.mem[(a["st"] + a["pos"]) // 2] = np.int16(self.counter % 30000)
                    self.counter += 1
                    a["pos"] = (a["pos"] + 2) % a["sz"]
            self.replies.append([a["pos"]])
        elif cmd == "ADCMEM,?":
            self.replies.append([0 if self.adc["done"] else -128])
        elif f[:2] == ["EVENT", "I"]:
            a = self.adc
            if int(f[2]) & 16 and a and not a["running"]:
                n = a["sz"] // 2
                self.mem[a["st"] // 2:a["st"] // 2 + n] = np.arange(n, dtype=np.int16)
                a["done"] = True
        elif f[0] == "ADC" and len(f) == 2:
            self.replies.append([16384])
        elif f[0] == "BOGUS":
            self.error = (255, 0)


def make(**kw):
    fake = Fake1401(**kw)
    dev = CED1401Device(CEDConfig(), lib=fake)
    dev.open()
    return fake, dev


def test_clock_planning():
    assert factor_pair(100) == (2, 50)
    assert factor_pair(3) is None
    assert factor_pair(2 * 65537) is None  # second factor out of 16-bit range
    n, adc, dac = plan_clock(20000.0, 2, 4e6)
    assert (n, adc, dac) == (100, (2, 50), (2, 100))
    assert 4e6 / (n * 2) == 20000.0
    for rate, nch in [(10000, 1), (25000, 2), (50000, 2), (33333, 3), (12345.6, 4), (100, 1)]:
        n, (pa, ca), (pd, cd) = plan_clock(rate, nch, 4e6)
        assert pa * ca == n and pd * cd == n * nch
        assert all(2 <= v <= 65535 for v in (pa, ca, pd, cd))
        assert 4e6 / (n * nch) == pytest.approx(rate, rel=0.01)


def test_open_reports_the_unit():
    fake, dev = make()
    assert fake.loaded == ("", "ADCMEM,MEMDAC")
    assert dev.info.name == "CED Micro1401-3"
    assert (dev.info.n_adc, dev.info.n_dac) == (4, 2)
    assert dev.info.adc_range_v == 5.0 and dev.info.serial == "4321"
    assert dev.info.max_aggregate_rate_hz == 500e3
    assert dev.actual_rate(20000, 2) == 20000.0
    assert dev.actual_skew(20000, 2) == pytest.approx(25e-6)


def test_old_1401_types_are_refused():
    with pytest.raises(DeviceError, match="not supported"):
        make(kind=1)


def test_sweep_commands_and_synchronised_start():
    fake, dev = make()
    wave = np.zeros((4000, 1), dtype=np.float32)
    wave[1000:1010, 0] = 5.0
    fake.sent.clear()
    fs = dev.arm_sweep([0, 1], 20000.0, 4000, [0], wave)
    assert fs == 20000.0
    assert fake.sent == [
        "CLEAR",
        "EVENT,D,24", "EVENT,M,128",  # external E3/E4 off, internal events pulse
        "ERR",
        "MEMDAC,I,2,16000,8000,0,1,HT,2,100",  # DAC after the ADC area, one update per frame, waits for E3
        "ADCMEM,I,2,0,16000,0 1,1,HT,2,50",  # two channels, one per tick, waits for E4
        "ERR",
    ]
    # the stimulus was uploaded as counts: +5 V clips to the top code
    dac = fake.mem[8000:12000]
    assert dac[1000] == 32767 and dac[999] == 0 and dac[1010] == 0
    assert not dev.sweep_ready()
    dev.trigger_sweep()
    assert fake.sent[-1] == "EVENT,I,24"  # one pulse starts DAC and ADC together
    assert dev.sweep_ready()
    data = dev.read_sweep()
    assert data.shape == (4000, 2)
    assert np.array_equal(data[:3], [[0, 1], [2, 3], [4, 5]])  # interleaved frames

    # the next identical sweep neither clears the unit nor uploads the stimulus again
    fake.sent.clear()
    dev.arm_sweep([0, 1], 20000.0, 4000, [0], wave)
    assert fake.sent[0].startswith("MEMDAC,I") and "CLEAR" not in fake.sent


def test_sweep_without_stimulus_and_external_trigger():
    fake, dev = make()
    fake.sent.clear()
    dev.arm_sweep([0], 10000.0, 1000, external_trigger=True)
    assert fake.sent[:3] == ["CLEAR", "EVENT,P,63", "EVENT,T,16"]  # Trigger input routed to the ADC start
    assert "ADCMEM,I,2,0,2000,0,1,HT,2,200" in fake.sent
    n = len(fake.sent)
    dev.trigger_sweep()  # waits for the external pulse: nothing is sent
    assert len(fake.sent) == n

    fake2 = Fake1401()
    dev2 = CED1401Device(CEDConfig(ext_trigger_rising=True), lib=fake2)
    dev2.open()
    dev2.arm_sweep([0], 10000.0, 1000, [1], np.zeros((1000, 1), dtype=np.float32), external_trigger=True)
    assert "EVENT,P,39" in fake2.sent and "EVENT,T,24" in fake2.sent  # E3 and E4 active-high


def test_continuous_ring_buffer_is_read_without_gaps_or_repeats():
    fake, dev = make(memory=1 << 16)
    fs = dev.start_continuous([0, 1], 20000.0)
    assert fs == 20000.0
    cmd = [c for c in fake.sent if c.startswith("ADCMEM,I")][-1]
    ring = int(cmd.split(",")[4])
    assert cmd == f"ADCMEM,I,2,0,{ring},0 1,0,H,2,50"  # repeat count 0 = for ever, immediate start
    assert ring % 8 == 0 and ring <= (1 << 16) - 1024
    fake.step_bytes = 5000  # deliberately not a multiple of a frame, and wraps the ring many times
    got = []
    for _ in range(60):
        dev._t_read = 1e18  # keep the overrun timer out of this test
        got.append(dev.read_available())
    data = np.concatenate(got).ravel()
    assert len(data) > 3 * ring // 2  # wrapped several times
    assert np.array_equal(data, np.arange(len(data)) % 30000)
    assert dev.overruns == 0


def test_continuous_overrun_is_detected():
    fake, dev = make(memory=1 << 16)
    dev.start_continuous([0], 20000.0)
    fake.step_bytes = 400
    dev.read_available()
    dev._t_read -= 60.0  # a minute without reading: the ring has wrapped
    assert len(dev.read_available()) == 0
    assert dev.overruns == 1
    assert len(dev.read_available()) > 0  # resynchronised and running again


def test_continuous_with_stimulus_starts_both_on_one_event():
    fake, dev = make()
    wave = np.zeros((10000, 1), dtype=np.float32)
    wave[100:110, 0] = 5.0
    fake.sent.clear()
    dev.start_continuous([0, 1], 20000.0, [0], wave)
    ring = int([c for c in fake.sent if c.startswith("ADCMEM,I")][0].split(",")[4])
    assert f"MEMDAC,I,2,{ring},20000,0,0,HT,2,100" in fake.sent  # repeats for ever, after the ADC ring
    assert f"ADCMEM,I,2,0,{ring},0 1,0,HT,2,50" in fake.sent
    assert fake.sent[-1] == "EVENT,I,24"
    assert fake.sent.index("EVENT,D,24") < fake.sent.index("EVENT,I,24")


def test_stop_kills_sampling_and_zeroes_the_dacs():
    fake, dev = make()
    dev.arm_sweep([0], 10000.0, 1000, [1], np.ones((1000, 1), dtype=np.float32))
    fake.sent.clear()
    dev.stop()
    assert fake.sent == ["ADCMEM,K", "MEMDAC,K", "DAC,1,0", "ERR"]
    dev.close()
    assert fake.closed


def test_1401_errors_become_readable_messages():
    fake, dev = make()
    fake.error = (31, 0)
    with pytest.raises(DeviceError, match="sampling too fast"):
        dev.arm_sweep([0], 10000.0, 1000)
    with pytest.raises(DeviceError, match="DAC range"):
        dev.arm_sweep([0], 10000.0, 1000, [0], np.full((1000, 1), 7.0, dtype=np.float32))
    with pytest.raises(DeviceError, match="memory"):
        dev.arm_sweep([0, 1], 50000.0, 10_000_000)
    assert dev._optional("BOGUS,1;", 42) == 42  # unknown optional query falls back quietly
    assert dev.read_adc(0) == pytest.approx(2.5)


@pytest.mark.parametrize("encoding", ["utf-16-le", "latin-1"])
def test_library_error_text_is_read_whole_in_either_character_width(encoding):
    """The 64-bit Use1401 writes wide characters; read as bytes they stopped after one letter."""
    import ctypes

    from nmjrec.hardware.ced1401 import Use1401

    messages = {-581: "The 1401 device driver cannot be found\nUSB:   check plugged in and powered", -1: ""}
    width = len("x".encode(encoding))

    class Lib:
        def U14GetErrorString(self, code, buf, max_chars):
            assert (max_chars + 1) * width <= ctypes.sizeof(buf)  # room for the terminator too
            data = (messages[code][:max_chars] + "\0").encode(encoding)
            ctypes.memmove(buf, data, len(data))

    use = object.__new__(Use1401)
    use.lib = Lib()
    assert use.error_string(-581) == "The 1401 device driver cannot be found; USB:   check plugged in and powered"
    assert use.error_string(-1) == "error -1"


class TimedFake1401(Fake1401):
    """The emulated unit, with a ring buffer that fills at the programmed clock rate."""

    path = "emulated"

    def _run(self, cmd):
        f = cmd.split(",")
        if f[0] == "ADCMEM" and f[1] == "I":
            self.tick_hz = 4e6 / (int(f[8]) * int(f[9]))
            self.t_last, self.owed = time.perf_counter(), 0.0
        elif cmd == "ADCMEM,P" and self.adc["running"] and self.adc["rpt"] == 0:
            now = time.perf_counter()
            self.owed += (now - self.t_last) * self.tick_hz * 2
            self.t_last = now
            self.step_bytes = int(self.owed) // 2 * 2
            self.owed -= self.step_bytes
        super()._run(cmd)


def test_rig_check_passes_on_a_healthy_unit_and_reports_a_broken_clock(capsys):
    from nmjrec.config import default_rig
    from nmjrec.tools.ced_check import Report, check

    rig = default_rig()
    rep = Report(None)
    check(rig, rep, seconds=0.4, lib=TimedFake1401())
    text = "\n".join(rep.lines)
    assert rep.failed == 0, text
    assert "CED Micro1401-3, serial 4321" in text
    assert "No overruns" in text and "Sample count agrees" in text
    assert "2000 samples per channel returned" in text  # the 100 ms triggered sweep

    class HalfSpeed(TimedFake1401):  # a unit whose clock runs at half the programmed rate
        def _run(self, cmd):
            super()._run(cmd)
            if cmd.startswith("ADCMEM,I"):
                self.tick_hz /= 2

    rep = Report(None)
    check(rig, rep, seconds=0.4, lib=HalfSpeed())
    assert rep.failed == 1
    assert any("FAIL" in line and "where 20000 Hz was set" in line for line in rep.lines)

    class Unplugged(TimedFake1401):
        def open(self, unit):
            raise DeviceError("Could not open the CED 1401: no 1401 found (code -501).")

    rep = Report(None)
    assert check(rig, rep, lib=Unplugged()) is None
    assert rep.failed == 1 and "no 1401 found" in "\n".join(rep.lines)
