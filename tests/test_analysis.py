"""Analysis checked against the simulator's ground truth."""
import numpy as np
import pytest

from nmjrec.analysis import (DetectionParams, EPPParams, OnlineDetector, correct_nls, detect_events, measure_epps,
                             normalize_amplitude, quantal_content_direct, quantal_content_failures,
                             summarize_events, template_match)
from nmjrec.hardware.simulated import NMJModel, NMJParams
from nmjrec.waveforms import biexp_kernel

FS = 20000.0


def _match(truth_t, found_t, tol=0.0015):
    """Number of true events that have a detection within ``tol`` seconds."""
    found_t = np.sort(found_t)
    idx = np.searchsorted(found_t, truth_t)
    hits = 0
    for t, i in zip(truth_t, idx):
        near = [found_t[j] for j in (i - 1, i) if 0 <= j < len(found_t)]
        hits += any(abs(t - f) <= tol for f in near)
    return hits


def test_template_match_peaks_at_onset():
    k = biexp_kernel(FS, 0.5, 3.0)
    x = np.random.default_rng(0).normal(0, 0.05, 4000)
    x[1000:1000 + len(k)] += k
    template = np.concatenate((np.zeros(20), k))
    crit, scale = template_match(x, template)
    i = int(np.argmax(crit))
    assert abs(i + 20 - 1000) <= 2
    assert scale[i] == pytest.approx(1.0, abs=0.1)


def test_mepp_detection_recovers_ground_truth():
    params = NMJParams(mepp_rate_hz=2.0)
    model = NMJModel(FS, params, np.random.default_rng(1))
    vm = model.generate(int(FS * 120))
    truth_t = np.array(model.truth["mepp_t"])
    truth_a = np.array(model.truth["mepp_amp"])

    ev = detect_events(vm, FS, DetectionParams(rise_ms=params.rise_ms, decay_ms=params.decay_ms))

    # isolated events above the amplitude floor must essentially all be found
    isolated = np.ones(len(truth_t), dtype=bool)
    gaps = np.diff(truth_t)
    isolated[1:] &= gaps > 0.03
    isolated[:-1] &= gaps > 0.03
    target = truth_t[isolated & (truth_a > 0.3) & (truth_t > 0.01) & (truth_t < 119.9)]
    assert _match(target, ev.onset_s) / len(target) > 0.97
    # and hardly anything is invented
    assert _match(ev.onset_s, truth_t) / len(ev) > 0.98

    s = summarize_events(ev, params.standard_rmp_mv, params.reversal_mv)
    assert s["frequency_hz"] == pytest.approx(len(truth_t) / 120.0, rel=0.08)
    assert s["amp_mean"] == pytest.approx(truth_a[truth_a > 0.3].mean(), rel=0.06)
    # normalising to -75 mV recovers the model's quantal size
    assert s["amp_norm_mean"] == pytest.approx(params.mepp_amp_mv, rel=0.06)
    assert s["rmp_mean"] == pytest.approx(params.rmp_mv, abs=1.5)
    assert 0.3 < s["rise_ms_mean"] < 1.5
    assert s["decay_ms_mean"] == pytest.approx(params.decay_ms, rel=0.25)


def test_detection_is_quiet_on_pure_noise():
    params = NMJParams(mepp_rate_hz=0.0)
    vm = NMJModel(FS, params, np.random.default_rng(2)).generate(int(FS * 60))
    assert len(detect_events(vm, FS)) == 0


def test_exclusion_windows_remove_events_and_time():
    model = NMJModel(FS, NMJParams(mepp_rate_hz=3.0), np.random.default_rng(3))
    vm = model.generate(int(FS * 20))
    ev = detect_events(vm, FS, exclude=[(5.0, 15.0)])
    assert ev.analysed_s == pytest.approx(10.0, abs=0.01)
    assert not np.any((ev.onset_s > 5.0) & (ev.onset_s < 15.0))


def test_online_detector_matches_offline():
    model = NMJModel(FS, NMJParams(mepp_rate_hz=2.0), np.random.default_rng(4))
    vm = model.generate(int(FS * 30))
    offline = detect_events(vm, FS)
    online = OnlineDetector(FS)
    times = []
    for i in range(0, len(vm), 1777):  # awkward chunk size on purpose
        times.extend(online.feed(vm[i:i + 1777]).onset_s)
    times = np.array(times)
    assert len(times) == len(np.unique(np.round(times, 4)))  # no duplicates
    covered = offline.onset_s[(offline.onset_s > 0.05) & (offline.onset_s < online.total_s)]
    assert _match(covered, times) / len(covered) > 0.97


def _sweeps(params, n_sweeps, seed, stim_s=0.05, n_pulses=1, rate=50.0, gap_s=2.0, dur_s=0.2):
    model = NMJModel(FS, params, np.random.default_rng(seed))
    stim = stim_s + np.arange(n_pulses) / rate
    idx = np.round(stim * FS).astype(int)
    out = []
    for _ in range(n_sweeps):
        out.append(model.generate(int(dur_s * FS), idx))
        model.skip(gap_s - dur_s)
    return model, stim, out


def test_epp_amplitude_and_kinetics():
    params = NMJParams(mepp_rate_hz=0.0)
    model, stim, sweeps = _sweeps(params, 30, seed=5)
    tables = [measure_epps(x, FS, stim, EPPParams(), sweep=i) for i, x in enumerate(sweeps)]
    amp = np.array([t.amplitude[0] for t in tables])
    truth = np.array(model.truth["epp_amp"])
    assert np.allclose(amp, truth, rtol=0.03, atol=0.15)
    lat = np.array([t.latency_ms[0] for t in tables])
    assert np.all((lat > 1.4) & (lat < 2.2))  # 1.5 ms synaptic delay + foot of the rise
    rmp = np.array([t.rmp[0] for t in tables])
    assert np.all(np.abs(rmp - params.rmp_mv) < 2.0)


def test_quantal_content_direct_method():
    params = NMJParams(mepp_rate_hz=0.0)
    model, stim, sweeps = _sweeps(params, 60, seed=6)
    t = [measure_epps(x, FS, stim, sweep=i) for i, x in enumerate(sweeps)]
    amp = np.array([x.amplitude[0] for x in t])
    vm = np.array([x.baseline[0] for x in t])
    qc = quantal_content_direct(amp, vm, params.mepp_amp_mv, params.standard_rmp_mv, params.reversal_mv,
                                params.nls_factor)
    true_m = np.mean(model.truth["epp_quanta"])
    assert qc["quantal_content"] == pytest.approx(true_m, rel=0.05)
    # without the non-linear summation correction the estimate is far too low
    naive = normalize_amplitude(amp, vm).mean() / params.mepp_amp_mv
    assert naive < 0.8 * true_m


def test_train_depression_is_measured_per_pulse():
    params = NMJParams(mepp_rate_hz=0.0, release_fraction=0.1)
    model, stim, sweeps = _sweeps(params, 1, seed=7, n_pulses=20, rate=50.0, dur_s=0.6)
    t = measure_epps(sweeps[0], FS, stim)
    assert len(t) == 20
    truth = np.array(model.truth["epp_amp"])
    # each EPP is measured from its own foot, so it must match the model's EPP size
    assert np.allclose(t.amplitude, truth, rtol=0.08, atol=0.3)
    assert t.amplitude[-5:].mean() < 0.7 * t.amplitude[0]


def test_corrections_are_consistent():
    # a 40-quanta EPP of 0.9 mV quanta at -75 mV, summed non-linearly
    linear = 36.0
    actual = linear / (1 + 0.8 * linear / 75.0)
    assert correct_nls(actual, -75.0) == pytest.approx(linear)
    assert normalize_amplitude(1.0, -60.0) == pytest.approx(1.25)
    assert np.isnan(correct_nls(74.0, -75.0, f=1.0))  # EPP at the reversal potential: undefined
    assert quantal_content_failures(100, 37) == pytest.approx(np.log(100 / 37))
