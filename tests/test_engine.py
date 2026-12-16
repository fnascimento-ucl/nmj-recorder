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


def test_a_fresh_copy_starts_from_the_rig_settings_kept_with_the_program(tmp_path):
    """rig_defaults.json travels with the program; rig_config.json is each PC's own working copy."""
    import json

    rig = default_rig()
    rig.device, rig.sample_rate_hz, rig.adc_range_v = "ced1401", 10000.0, 10.0
    rig.channels[0].adc, rig.channels[1].adc = 1, 0
    rig.data_dir = str(tmp_path / "somebody" / "data")
    shipped = rig.save_as_rig_defaults(tmp_path)
    assert shipped.name == "rig_defaults.json" and "data_dir" not in json.loads(shipped.read_text())

    fresh = RigConfig.load(tmp_path / "rig_config.json")  # no working copy yet
    assert (fresh.device, fresh.sample_rate_hz, fresh.adc_range_v) == ("ced1401", 10000.0, 10.0)
    assert [(c.role, c.adc) for c in fresh.channels] == [("vm", 1), ("im", 0)]
    assert fresh.data_dir == RigConfig().data_dir != rig.data_dir  # this PC's own Documents folder

    fresh.sample_rate_hz = 20000.0  # once the PC has its own settings, those are used
    fresh.save(tmp_path / "rig_config.json")
    assert RigConfig.load(tmp_path / "rig_config.json").sample_rate_hz == 20000.0

    # the file in the project itself is valid and is this rig's wiring
    from nmjrec.config import PROJECT_DIR, RIG_DEFAULTS_NAME
    project = RigConfig.from_dict(json.loads((PROJECT_DIR / RIG_DEFAULTS_NAME).read_text(encoding="utf-8")))
    assert project.validate() == [] and project.channel_by_role("vm") is not None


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


# ---- resistance: current injected through the amplifier ---------------------------------
def _rig_with_current_command(**params):
    from nmjrec.config import CURRENT_OUTPUT

    rig = default_rig()
    out = next(o for o in rig.outputs if o.name == CURRENT_OUTPUT)
    assert out.enabled is False and rig.current_output() is None  # off until the user wires and enables it
    out.enabled = True
    dev = SimulatedDevice(realtime=False, seed=4, params=NMJParams(**params))
    dev.apply_rig(rig)
    dev.open()
    return rig, dev, Engine(dev, rig)


def _test_pulse(rig, amp_na=-1.0, rate_hz=5.0, width_s=0.03, nerve_rate_hz=None):
    cur = rig.current_output().name
    if nerve_rate_hz is None:
        return Protocol("Resistance test", sweep_duration_s=1.0 / rate_hz,
                        trains=[PulseTrain(cur, start_s=0.05, width_s=width_s, amplitude=amp_na)])
    period = 1.0 / nerve_rate_hz
    return Protocol("Stimulation and resistance test", sweep_duration_s=period, trains=[
        PulseTrain(rig.nerve_output().name, start_s=0.05),
        PulseTrain(cur, start_s=0.15, n_pulses=int((period - 0.25) * rate_hz), rate_hz=rate_hz, width_s=width_s,
                   amplitude=amp_na)])


def test_resistance_is_read_from_a_recording_with_test_pulses(tmp_path):
    from nmjrec.analysis import measure_steps, summarize_steps

    rig, dev, eng = _rig_with_current_command(mepp_rate_hz=2.0)
    path = tmp_path / "r.h5"
    eng.start_continuous(path, stim=_test_pulse(rig, nerve_rate_hz=1.0))
    while eng.frames < 20000 * 6:
        time.sleep(0.01)
    eng.stop()
    assert eng.last_error is None
    with Recording(path) as rec:
        vm, im = rec.read("vm"), rec.read("im")
        s = summarize_steps(measure_steps(vm, im, rec.fs))
        assert s["n"] >= 30 and s["di_median_na"] == pytest.approx(1.0, abs=0.02)
        assert s["r_median_mohm"] == pytest.approx(15.6, rel=0.03)  # 15 electrode + 0.6 fibre, bridge unbalanced
        # nerve stimuli and test pulses are stored apart; the default is the nerve only
        nerve, pulses = rec.stim_times(), rec.stim_times(rig.current_output().name)
        assert rec.stim_outputs == ["Nerve stim", "Current command"]
        assert np.allclose(np.diff(nerve), 1.0) and len(nerve) in (6, 7)
        assert len(pulses) == 3 * len(nerve) and not np.isin(np.round(nerve, 4), np.round(pulses, 4)).any()
        epp = measure_epps(vm, rec.fs, nerve)  # EPPs are still found at the nerve stimuli
        assert np.nanmean(epp.amplitude) > 10

    # test pulses only: nothing may be mistaken for a nerve stimulus
    path2 = tmp_path / "r2.h5"
    eng.start_continuous(path2, stim=_test_pulse(rig))
    while eng.frames < 20000 * 2:
        time.sleep(0.01)
    eng.stop()
    with Recording(path2) as rec:
        assert len(rec.stim_times()) == 0 and len(rec.stim_times("Current command")) >= 9


def test_resistance_with_the_bridge_balanced_and_with_current_from_the_amplifier():
    from nmjrec.analysis import OnlineResistance

    # bridge balanced: the fibre's input resistance alone
    rig, dev, eng = _rig_with_current_command(bridge_balance=1.0, input_mohm=0.9)
    meter, values = OnlineResistance(20000.0), []
    eng.on_block = lambda b: values.extend(meter.feed(b.data[:, 0], b.data[:, 1]).r_mohm)
    eng.start_continuous(stim=_test_pulse(rig, amp_na=-2.0))
    while eng.frames < 20000 * 3:
        time.sleep(0.01)
    eng.stop()
    assert len(values) >= 20 and np.median(values) == pytest.approx(0.9, rel=0.05)

    # no DAC involved at all: the amplifier's own step command, seen only through the Im channel
    rig, dev, eng = make(seed=6)
    assert rig.current_output() is None
    dev.manual_pulse = (0.5, 0.4, 0.05)  # +0.5 nA for 50 ms every 400 ms
    meter, values = OnlineResistance(20000.0), []
    eng.on_block = lambda b: values.extend(meter.feed(b.data[:, 0], b.data[:, 1]).r_mohm)
    eng.start_continuous()
    while eng.frames < 20000 * 3:
        time.sleep(0.01)
    eng.stop()
    assert len(values) >= 10 and np.median(values) == pytest.approx(15.6, rel=0.03)


def test_test_pulses_are_never_counted_as_mepps():
    """A fibre with no MEPPs at all, pulsed through a bridge that is not balanced, then one that is."""
    from nmjrec.analysis import DetectionParams, OnlineDetector, OnlineResistance, detect_events

    for balance, amp in ((0.0, -1.0), (0.0, 1.0), (1.0, -1.0)):
        rig, dev, eng = _rig_with_current_command(mepp_rate_hz=0.0, bridge_balance=balance)
        fs = 20000.0
        det, meter, false, vm = OnlineDetector(fs, DetectionParams()), OnlineResistance(fs), [], []

        def on_block(b):
            meter.feed(b.data[:, 0], b.data[:, 1])
            false.extend(det.feed(b.data[:, 0], meter.windows(b.t0 - 4.0)).onset_s)
            vm.append(b.data[:, 0].copy())

        eng.on_block = on_block
        eng.start_continuous(stim=_test_pulse(rig, amp_na=amp))
        while eng.frames < fs * 12:
            time.sleep(0.01)
        eng.stop()
        assert false == [] and 5.0 < det.total_s < 0.72 * 12  # 5 pulses a second, 59 ms set aside for each
        assert len(detect_events(np.concatenate(vm).astype(float), fs, DetectionParams())) == 0  # nor without help
