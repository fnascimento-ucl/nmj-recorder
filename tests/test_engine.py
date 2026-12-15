"""End-to-end acquisition with the simulated rig: engine -> file -> analysis."""
import time

import numpy as np
import pytest

from nmjrec.analysis import detect_events, measure_epps
from nmjrec.config import RigConfig, default_rig
from nmjrec.engine import Engine
from nmjrec.hardware.base import DeviceError
from nmjrec.hardware.simulated import NMJParams, SimulatedDevice
from nmjrec.protocol import Protocol, PulseTrain, presets
from nmjrec.storage import Recording, next_recording_path


def make(seed=0, **params):
    rig = default_rig()
    dev = SimulatedDevice(realtime=False, seed=seed, params=NMJParams(**params))
    dev.apply_rig(rig)
    dev.open()
    return rig, dev, Engine(dev, rig)


def wait_idle(eng, timeout=30.0):
    t0 = time.time()
    while eng.busy:
        assert time.time() - t0 < timeout, "engine did not finish"
        time.sleep(0.01)


def test_rig_config_round_trip(tmp_path):
    rig = default_rig()
    rig.sample_rate_hz = 25000.0
    rig.channels[0].volts_per_unit = 0.02
    rig.save(tmp_path / "rig.json")
    back = RigConfig.load(tmp_path / "rig.json")
    assert back.to_dict() == rig.to_dict()
    assert RigConfig.load(tmp_path / "missing.json").channels[0].role == "vm"
    assert rig.validate() == []


def test_protocol_waveform():
    rig = default_rig()
    p = presets()["Train 50 Hz, 1 s"]
    assert p.validate(20000.0, rig.outputs) == []
    dacs, wave = p.build_dac(20000.0, rig.outputs)
    assert dacs == [0] and wave.shape == (30000, 1)
    edges = np.flatnonzero(np.diff((wave[:, 0] > 2.5).astype(int)) == 1) + 1
    assert len(edges) == 50
    assert np.array_equal(edges, p.stim_samples(20000.0))
    assert np.allclose(np.diff(edges) / 20000.0, 0.02)
    assert wave[-1, 0] == 0.0 and wave.max() == pytest.approx(5.0)
    bad = Protocol(sweep_duration_s=0.1, trains=[PulseTrain("Nerve stim", start_s=0.2)])
    assert any("outside" in m for m in bad.validate(20000.0, rig.outputs))


def test_continuous_recording_round_trip(tmp_path):
    rig, dev, eng = make(seed=1, mepp_rate_hz=3.0)
    blocks = []
    eng.on_block = blocks.append
    path = next_recording_path(tmp_path, "m1 f01", "MEPP")
    eng.start_continuous(path, meta={"animal": "m1", "fibre": 1})
    while eng.frames < 20000 * 10:
        time.sleep(0.01)
    eng.add_note("test note")
    eng.stop()
    assert not eng.busy and eng.last_error is None
    assert path.name == "m1_f01_MEPP_001.h5"

    live = np.concatenate([b.data for b in blocks])
    with Recording(path) as rec:
        assert rec.mode == "continuous" and rec.fs == 20000.0
        assert rec.n_samples == len(live) >= 200000
        assert [c["name"] for c in rec.channels] == ["Vm", "Im"]
        vm = rec.read("vm")
        assert np.allclose(vm, live[:, 0], atol=1e-3)  # file == what was displayed
        assert rec.meta["animal"] == "m1"
        assert rec.notes and rec.notes[0][1] == "test note"
        assert rec.rig["channels"][0]["volts_per_unit"] == 0.010
    # 16-bit resolution of the 10 Vm signal on a +/-5 V ADC: 15 uV at the cell
    assert np.min(np.diff(np.unique(vm))) == pytest.approx(5.0 / 32768 / 0.010, rel=1e-6)
    ev = detect_events(vm, 20000.0)
    truth = np.array(dev.model.truth["mepp_t"])
    assert len(ev) == pytest.approx(len(truth), rel=0.15)
    assert next_recording_path(tmp_path, "m1 f01", "MEPP").name == "m1_f01_MEPP_002.h5"


def test_recording_is_never_overwritten(tmp_path):
    rig, dev, eng = make()
    path = tmp_path / "a.h5"
    eng.start_continuous(path)
    eng.stop()
    with pytest.raises(FileExistsError):
        eng.start_continuous(path)
    assert not eng.busy


def test_continuous_with_stimulation_has_exact_stimulus_times(tmp_path):
    rig, dev, eng = make(seed=2, mepp_rate_hz=0.0)
    stim = Protocol("0.5 s period", sweep_duration_s=0.5, trains=[PulseTrain("Nerve stim", start_s=0.1)])
    path = tmp_path / "stim.h5"
    eng.start_continuous(path, stim=stim)
    while eng.frames < 20000 * 5:
        time.sleep(0.01)
    eng.stop()
    with Recording(path) as rec:
        t = rec.stim_times()
        vm = rec.read("vm")
        assert rec.stim_outputs == ["Nerve stim"]
    truth = np.array(dev.model.truth["epp_t"])
    assert len(t) == len(truth) >= 10
    assert np.allclose(t, truth, atol=1e-9)
    epps = measure_epps(vm, 20000.0, t)
    assert np.allclose(epps.amplitude, dev.model.truth["epp_amp"], rtol=0.05, atol=0.2)


def test_protocol_recording(tmp_path):
    rig, dev, eng = make(seed=3, mepp_rate_hz=0.0)
    sweeps = []
    eng.on_sweep = sweeps.append
    p = Protocol("fast", sweep_duration_s=0.1, n_sweeps=5, sweep_interval_s=0.13,
                 trains=[PulseTrain("Nerve stim", start_s=0.03)])
    path = tmp_path / "epp.h5"
    eng.start_protocol(p, path)
    wait_idle(eng)
    assert eng.last_error is None and len(sweeps) == 5
    with Recording(path) as rec:
        assert rec.mode == "episodic" and rec.n_sweeps == 5 and rec.n_samples == 2000
        starts = rec.sweep_start_s
        assert np.allclose(np.diff(starts), 0.13, atol=0.02)
        stim = rec.stim_times()
        assert np.allclose(stim, [0.03])
        assert rec.protocol["name"] == "fast"
        all_vm = rec.read_sweeps("vm")
        assert all_vm.shape == (5, 2000)
        amps = [measure_epps(rec.read("vm", sweep=i), rec.fs, stim).amplitude[0] for i in range(5)]
    assert np.allclose(amps, dev.model.truth["epp_amp"], rtol=0.05, atol=0.2)
    assert np.allclose(all_vm[2], sweeps[2].data[:, 0], atol=1e-3)


def test_stop_during_protocol_keeps_completed_sweeps(tmp_path):
    rig, dev, eng = make()
    p = Protocol("slow", sweep_duration_s=0.1, n_sweeps=50, sweep_interval_s=0.2,
                 trains=[PulseTrain("Nerve stim", start_s=0.03)])
    done = []
    eng.on_sweep = done.append
    eng.start_protocol(p, tmp_path / "partial.h5")
    while len(done) < 2:
        time.sleep(0.01)
    eng.stop()
    with Recording(tmp_path / "partial.h5") as rec:
        assert 2 <= rec.n_sweeps < 50


def test_bad_settings_are_refused_before_anything_starts(tmp_path):
    rig, dev, eng = make()
    rig.channels[1].adc = 0  # two channels on one input
    with pytest.raises(DeviceError, match="same ADC"):
        eng.start_continuous()
    rig.channels[1].adc = 12
    with pytest.raises(DeviceError, match="ADC 12"):
        eng.start_continuous()
    rig.channels[1].adc = 1
    with pytest.raises(DeviceError, match="not defined"):
        eng.start_protocol(Protocol(trains=[PulseTrain("No such output")]))
    assert not eng.busy and not list(tmp_path.iterdir())


def test_loopback_measures_dac_latency():
    from nmjrec.tools.latency import measure_dac_latency

    rig, dev, eng = make()
    dev.loopback = {3: 0}  # DAC 0 wired to ADC 3; the simulator delays it by one sample
    latency = measure_dac_latency(dev, dac=0, adc=3, rate_hz=20000.0)
    # the edge lies between the last fine sample of one frame and the first of the next
    assert latency == pytest.approx(1 / 20000.0, abs=1 / (8 * 20000.0))
