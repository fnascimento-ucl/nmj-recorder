"""ABF copies, read back with two independent readers (pyabf and Neo) when they are installed."""
import datetime as dt
import struct
import time

import numpy as np
import pytest

from nmjrec.abf import export_abf, write_abf
from nmjrec.config import default_rig
from nmjrec.engine import Engine
from nmjrec.hardware.simulated import NMJParams, SimulatedDevice
from nmjrec.protocol import Protocol, PulseTrain
from nmjrec.storage import Recording

# Vm on ADC 1 and Im on ADC 0, as on the rig: the data columns are not in ADC order
CHANNELS = [dict(name="Vm", units="mV", adc=1, scale=10.0 / 32768 / 0.010, offset=0.0),
            dict(name="Im", units="nA", adc=0, scale=10.0 / 32768 / 0.100, offset=0.25)]


def physical(raw):
    return np.stack([raw[..., i] * c["scale"] - c["offset"] for i, c in enumerate(CHANNELS)], axis=-1)


def test_gap_free_file_is_read_back_exactly(tmp_path):
    pyabf = pytest.importorskip("pyabf")
    rng = np.random.default_rng(0)
    raw = rng.integers(-32768, 32767, size=(30001, 2), dtype=np.int16)
    path = write_abf(tmp_path / "gapfree.abf", raw, 20000.0, CHANNELS, adc_range_v=10.0,
                     created=dt.datetime(2026, 12, 16, 11, 40, 34, 250000), comment="m12 EDL fibre 3",
                     notes=[(0.5, "drug on")])
    want = physical(raw)
    abf = pyabf.ABF(str(path))
    assert abf.channelCount == 2 and abf.sweepCount == 1 and abf.dataRate == 20000
    assert abf.adcNames == ["Vm", "Im"] and abf.adcUnits == ["mV", "nA"]
    assert abf.abfDateTime == dt.datetime(2026, 12, 16, 11, 40, 34, 250000)
    assert "m12 EDL fibre 3" in abf.abfFileComment and abf.tagComments[0].strip() == "drug on"
    for ch in range(2):
        abf.setSweep(0, channel=ch)
        assert len(abf.sweepY) == 30001
        assert np.allclose(abf.sweepY, want[:, ch], rtol=1e-6, atol=1e-6)
        assert abf.sweepX[0] == 0.0 and abf.sweepX[-1] == pytest.approx(30000 / 20000.0)  # time from 0, continuous
    assert path.stat().st_size % 512 == 0 and not list(tmp_path.glob("*.part"))


def test_gap_free_file_in_neo(tmp_path):
    neo = pytest.importorskip("neo")
    raw = np.arange(-4000, 4000, dtype=np.int16).reshape(-1, 2)
    path = write_abf(tmp_path / "neo.abf", raw, 10000.0, CHANNELS, adc_range_v=10.0)
    seg = neo.io.AxonIO(str(path)).read_block(signal_group_mode="split-all").segments[0]
    assert len(seg.analogsignals) == 2
    want = physical(raw)
    for ch, sig in enumerate(seg.analogsignals):
        assert sig.name == CHANNELS[ch]["name"] and str(sig.units.dimensionality) == CHANNELS[ch]["units"]
        assert float(sig.sampling_rate.rescale("Hz")) == pytest.approx(10000.0)
        assert np.allclose(sig.magnitude[:, 0], want[:, ch], rtol=1e-5, atol=1e-5)


def test_sweeps_become_episodes_with_their_start_times(tmp_path):
    pyabf = pytest.importorskip("pyabf")
    neo = pytest.importorskip("neo")
    rng = np.random.default_rng(1)
    raw = rng.integers(-20000, 20000, size=(4, 2000, 2), dtype=np.int16)
    starts = [0.0, 2.0, 4.001, 6.0]
    path = write_abf(tmp_path / "sweeps.abf", raw, 20000.0, CHANNELS, adc_range_v=10.0, episodic=True,
                     sweep_start_s=starts)
    want = physical(raw)
    abf = pyabf.ABF(str(path))
    assert abf.sweepCount == 4 and abf.channelCount == 2 and abf.sweepPointCount == 2000
    for s in range(4):
        for ch in range(2):
            abf.setSweep(s, channel=ch)
            assert np.allclose(abf.sweepY, want[s, :, ch], rtol=1e-6, atol=1e-6)
    block = neo.io.AxonIO(str(path)).read_block(signal_group_mode="split-all")
    assert len(block.segments) == 4
    assert [float(seg.t_start.rescale("s")) for seg in block.segments] == pytest.approx(starts, abs=1e-4)
    assert np.allclose(block.segments[3].analogsignals[0].magnitude[:, 0], want[3, :, 0], rtol=1e-5, atol=1e-5)


def test_what_cannot_be_an_abf_is_refused(tmp_path):
    raw = np.zeros((10, 2), dtype=np.int16)
    same_adc = [dict(CHANNELS[0]), dict(CHANNELS[1], adc=1)]
    with pytest.raises(ValueError, match="own ADC input"):
        write_abf(tmp_path / "a.abf", raw, 20000.0, same_adc, adc_range_v=10.0)
    with pytest.raises(ValueError, match="do not fit"):
        write_abf(tmp_path / "b.abf", raw[:, :1], 20000.0, CHANNELS, adc_range_v=10.0)
    assert not list(tmp_path.iterdir())


def _engine(**params):
    rig = default_rig()
    rig.channels[0].adc, rig.channels[1].adc = 1, 0  # as on the rig
    dev = SimulatedDevice(realtime=False, seed=4, params=NMJParams(**params))
    dev.apply_rig(rig)
    dev.open()
    return rig, Engine(dev, rig)


def _wait(eng):
    t0 = time.time()
    while eng.busy:
        assert time.time() - t0 < 30
        time.sleep(0.01)


def test_every_recording_gets_an_abf_with_all_its_channels(tmp_path):
    pyabf = pytest.importorskip("pyabf")
    rig, eng = _engine(mepp_rate_hz=2.0)
    done = []
    eng.on_state = lambda state, info: done.append(info) if state == "idle" else None
    path = tmp_path / "rec.h5"
    eng.start_continuous(path, meta={"preparation": "m1", "fibre": 2})
    while eng.frames < 20000 * 2:
        time.sleep(0.01)
    eng.add_note("a note")
    time.sleep(0.1)
    eng.stop()
    assert eng.last_error is None and done[-1]["abf"] == str(tmp_path / "rec.abf")
    abf = pyabf.ABF(str(tmp_path / "rec.abf"))
    with Recording(path) as rec:
        assert abf.adcNames == ["Vm", "Im"] and abf.channelCount == 2
        assert abf.dataRate == rec.fs and abf.sweepPointCount == rec.n_samples
        for ch, name in enumerate(("vm", "im")):
            abf.setSweep(0, channel=ch)
            assert np.allclose(abf.sweepY, rec.read(name), rtol=1e-6, atol=1e-6)
        assert abf.tagComments[0].strip() == "a note"
    # the stored samples themselves are identical, not merely close
    stored = np.fromfile(tmp_path / "rec.abf", dtype="<i2", offset=12 * 512, count=2 * abf.sweepPointCount)
    with Recording(path) as rec:
        assert np.array_equal(stored.reshape(-1, 2), rec.raw[:])

    # switched off: no ABF; and exporting later gives the same file
    rig.save_abf = False
    eng.start_continuous(tmp_path / "no_abf.h5")
    while eng.frames < 2000:
        time.sleep(0.01)
    eng.stop()
    assert not (tmp_path / "no_abf.abf").exists() and "abf" not in done[-1]
    assert export_abf(tmp_path / "no_abf.h5") == tmp_path / "no_abf.abf"


def test_a_protocol_leaves_the_current_channel_out(tmp_path):
    pyabf = pytest.importorskip("pyabf")
    rig, eng = _engine(mepp_rate_hz=0.0)
    sweeps = []
    eng.on_sweep = sweeps.append
    p = Protocol("fast", sweep_duration_s=0.1, n_sweeps=3, sweep_interval_s=0.13,
                 trains=[PulseTrain("Nerve stim", start_s=0.03)])
    eng.start_protocol(p, tmp_path / "epp.h5")
    _wait(eng)
    assert eng.last_error is None and [c.name for c in eng.channels] == ["Vm"]
    assert all(s.data.shape == (2000, 1) for s in sweeps)
    with Recording(tmp_path / "epp.h5") as rec:
        assert [c["name"] for c in rec.channels] == ["Vm"] and rec.raw.shape == (3, 2000, 1)
        vm = rec.read_sweeps("vm")
        starts = rec.sweep_start_s
    abf = pyabf.ABF(str(tmp_path / "epp.abf"))
    assert abf.channelCount == 1 and abf.sweepCount == 3 and abf.adcNames == ["Vm"]
    abf.setSweep(2)
    assert np.allclose(abf.sweepY, vm[2], rtol=1e-6, atol=1e-6)
    # the synch array holds each sweep's start, in multiplexed samples (here: one channel)
    with open(tmp_path / "epp.abf", "rb") as f:
        head = f.read(6144)
        block, n = struct.unpack_from("<ii", head, 92)
        f.seek(block * 512)
        synch = np.frombuffer(f.read(8 * n), dtype="<i4").reshape(n, 2)
    assert n == 3 and np.allclose(synch[:, 0] / 20000.0, starts, atol=1e-4) and set(synch[:, 1]) == {2000}

    # on request the current is recorded as before
    eng.start_protocol(p, tmp_path / "with_im.h5", include_current=True)
    _wait(eng)
    with Recording(tmp_path / "with_im.h5") as rec:
        assert [c["name"] for c in rec.channels] == ["Vm", "Im"]
