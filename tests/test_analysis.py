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
    # the 15 ms before the window are not searched either: the template would reach into it
    assert ev.analysed_s == pytest.approx(10.0 - 0.015, abs=0.001)
    assert not np.any((ev.onset_s > 5.0 - 0.015) & (ev.onset_s < 15.0))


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


def test_no_driving_force_scaling_near_or_beyond_the_reversal_potential():
    """At -75 mV nothing changes; within 10 mV of 0 mV, or positive, there is no number rather than a
    huge or negative one (that is where a negative quantal content came from)."""
    vm = np.array([-75.0, -60.0, -10.0, -9.0, -0.4, 0.0, 0.3, 40.0])
    out = normalize_amplitude(np.full(len(vm), 1.0), vm, -75.0, 0.0)
    assert out[:3] == pytest.approx([1.0, 1.25, 7.5])
    assert np.all(np.isnan(out[3:]))
    assert float(normalize_amplitude(2.0, -50.0)) == pytest.approx(3.0)
    # quantal content: sweeps near 0 mV are left out, never counted with the wrong sign
    qc = quantal_content_direct([20.0, 20.0, 20.0], [-70.0, 0.3, -0.2], 1.0)
    assert qc["n"] == 1 and qc["quantal_content"] > 0
    none = quantal_content_direct([20.0, 20.0], [0.3, -0.2], 1.0)
    assert none["n"] == 0 and np.isnan(none["quantal_content"])
    for bad_mepp in (0.0, -0.8, float("nan")):  # a MEPP size that cannot be a MEPP size
        assert np.isnan(quantal_content_direct([20.0], [-70.0], bad_mepp)["quantal_content"])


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


# ---- resistance from current steps -------------------------------------------------------
def _pulsed(fs=20000.0, seconds=3.0, amp_na=-1.0, width_s=0.03, rate_hz=5.0, re_mohm=12.0, rin_mohm=0.8,
            tau_ms=2.0, seed=0):
    """Vm (mV) and Im (nA) for current pulses through an electrode (instant) into a fibre (charging)."""
    from scipy.signal import lfilter

    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    i = np.zeros(n)
    for k in range(int(seconds * rate_hz)):
        a = int((0.05 + k / rate_hz) * fs)
        i[a:a + int(width_s * fs)] = amp_na
    alpha = 1.0 - np.exp(-1.0 / (tau_ms * 1e-3 * fs))
    membrane = lfilter([alpha], [1.0, alpha - 1.0], i * rin_mohm)
    vm = -72.0 + i * re_mohm + membrane + rng.normal(0.0, 0.06, n)
    return vm, i + rng.normal(0.0, 0.01, n)


def test_resistance_from_current_pulses():
    from nmjrec.analysis import measure_steps, summarize_steps

    fs = 20000.0
    vm, im = _pulsed(fs)
    steps = measure_steps(vm, im, fs)
    assert len(steps.edges_s) == 30 and len(steps) == 30  # 15 pulses, both edges of each
    assert np.allclose(steps.r_mohm, 12.8, rtol=0.02)  # electrode + fibre, the bridge not balanced
    assert np.allclose(np.abs(steps.di_na), 1.0, atol=0.01)
    assert np.allclose(steps.edges_na[:2], [-1.0, 1.0], atol=0.05)
    assert np.allclose(np.sort(steps.time_s)[:2], [0.05, 0.08], atol=0.0005)
    s = summarize_steps(steps)
    assert s["n"] == 30 and s["r_median_mohm"] == pytest.approx(12.8, rel=0.01)

    # bridge balanced: only the fibre's input resistance is left, and it is still resolved
    vm, im = _pulsed(fs, re_mohm=0.0, rin_mohm=0.8)
    assert np.median(measure_steps(vm, im, fs).r_mohm) == pytest.approx(0.8, rel=0.05)

    # no current steps, no resistance; noise alone is never taken for a step
    quiet = measure_steps(vm, np.random.default_rng(1).normal(0.0, 0.03, len(vm)), fs)
    assert len(quiet.edges_s) == 0 and summarize_steps(quiet) == {"n": 0}

    # a pulse too short for the membrane to charge is found, but not measured
    vm, im = _pulsed(fs, width_s=0.005)
    short = measure_steps(vm, im, fs)
    assert len(short.edges_s) == 30 and len(short) == 0

    # a step made while an evoked response is under way is found but not used
    vm, im = _pulsed(fs)
    clear = measure_steps(vm, im, fs).clear_of([(0.0, 0.06), (1.249, 1.30)])
    assert len(clear) == 30 - 1 - 2 and len(clear.edges_s) == 30  # 0.05 s; 1.25 and 1.28 s (its baseline overlaps)
    assert clear.time_s[0] == pytest.approx(0.08, abs=0.0005)

    # a slow change on a knob is not a step
    ramp = np.linspace(0.0, 2.0, int(fs))
    assert len(measure_steps(-70 + 12.8 * ramp, ramp, fs).edges_s) == 0


def test_online_resistance_matches_offline_whatever_the_chunking():
    from nmjrec.analysis import OnlineResistance, measure_steps

    fs = 20000.0
    vm, im = _pulsed(fs, seconds=4.0, amp_na=0.5, rate_hz=7.0, seed=3)
    offline = measure_steps(vm, im, fs)
    assert len(offline) == 56
    rng = np.random.default_rng(5)
    for sizes in ([2000], [137, 4096, 911], [50, 60, 70]):
        meter, got_t, got_r, i = OnlineResistance(fs), [], [], 0
        while i < len(vm):
            n = sizes[rng.integers(len(sizes))]
            out = meter.feed(vm[i:i + n], im[i:i + n])
            got_t.extend(out.time_s)
            got_r.extend(out.r_mohm)
            i += n
        # every step once, in order, the same as offline; only the very last may still be pending
        assert len(offline) - 1 <= len(got_t) <= len(offline)
        assert np.allclose(got_t, offline.time_s[:len(got_t)], atol=1e-9)
        assert np.allclose(got_r, offline.r_mohm[:len(got_r)], rtol=1e-9)
        # each pulse is seen as one stretch to leave out, from before its start to after its end
        w = meter.windows(0.0)
        assert len(w) == 28 and all(0.030 < b - a < 0.046 for a, b in w)


def test_pulses_are_left_out_whole_and_lone_steps_only_at_the_step():
    from nmjrec.analysis import exclusion_windows

    w = exclusion_windows([1.0, 1.03, 2.0, 4.0, 4.5], [-1.0, 1.02, 0.5, -1.0, 0.4], before_s=0.002, after_s=0.012)
    assert w == [pytest.approx((0.998, 1.042)),  # a pulse: on and off of the same size within a second
                 pytest.approx((1.998, 2.012)),  # a step that stays
                 pytest.approx((3.998, 4.012)), pytest.approx((4.498, 4.512))]  # undone only in part: two steps
    assert exclusion_windows([]) == []


def test_current_steps_are_not_mistaken_for_mepps():
    from nmjrec.analysis import exclusion_windows, find_edges

    fs = 20000.0
    for amp, re, rin, tau in [(-1.0, 0.0, 0.8, 2.0), (1.0, 0.0, 2.0, 1.0), (0.2, 12.0, 0.8, 2.0), (-0.5, 0.0, 1.5, 0.5)]:
        vm, im = _pulsed(fs, seconds=5.0, amp_na=amp, re_mohm=re, rin_mohm=rin, tau_ms=tau, seed=2)  # no MEPPs at all
        assert len(detect_events(vm, fs, DetectionParams())) == 0  # a step does not decay like a MEPP
    # the pulses are left out of the search altogether, and counted out of the time searched
    idx, size = find_edges(im, fs)
    windows = exclusion_windows(idx / fs, size)
    ev = detect_events(vm, fs, DetectionParams(), windows)
    assert len(windows) == 25 and len(ev) == 0
    # ... each with the 15 ms before it, in which the template would reach into the pulse
    assert ev.analysed_s == pytest.approx(5.0 - 25 * (0.044 + 0.015), abs=0.01)

    # the streaming detector leaves out the same stretches, and counts them out of the time it searched
    plain, det = OnlineDetector(fs), OnlineDetector(fs)
    for a in range(0, len(vm), 3000):
        assert len(plain.feed(vm[a:a + 3000])) == 0 and len(det.feed(vm[a:a + 3000], windows)) == 0
    lo = plain._left / fs
    hi = lo + plain.total_s  # what the plain detector searched, without a gap
    left_out = sum(max(0.0, min(b, hi) - max(a - 0.015, lo)) for a, b in windows)
    assert left_out > 0.9 and plain.total_s - det.total_s == pytest.approx(left_out, abs=25 * 2 / fs)


def _mepps_and_a_pulse(onsets, fs=20000.0, pulse=(1.100, 1.130)):
    """1 mV MEPPs at the given onsets and one current pulse seen through an unbalanced bridge (-15 mV)."""
    rng = np.random.default_rng(8)
    kernel = biexp_kernel(fs, 0.5, 3.0, 30.0)
    vm = -72.0 + rng.normal(0.0, 0.03, int(2.0 * fs))
    for t in onsets:
        i = int(t * fs)
        vm[i:i + len(kernel)] += 1.0 * kernel / kernel.max()
    vm[int(pulse[0] * fs):int(pulse[1] * fs)] -= 15.0
    return vm, [(pulse[0] - 0.002, pulse[1] + 0.012)]


def test_a_mepp_just_before_a_pulse_is_measured_without_reading_into_it():
    from nmjrec.analysis import average_event

    fs = 20000.0
    onsets = [0.20, 0.50, 0.80, 1.078, 1.40]  # the fourth is 22 ms before the pulse
    vm, windows = _mepps_and_a_pulse(onsets)
    ev = detect_events(vm, fs, DetectionParams(), windows)
    assert np.allclose(ev.onset_s, onsets, atol=0.0005)
    assert np.allclose(ev.amplitude, 1.0, atol=0.12)  # the one before the pulse included
    assert np.allclose(ev.decay_ms, 3.0, atol=0.5)  # its decay is not fitted through the pulse
    assert np.allclose(ev.halfwidth_ms, ev.halfwidth_ms[0], atol=0.5)
    t, mean, used = average_event(vm, fs, ev.onset_s, post_ms=25.0, exclude=windows)
    assert used == 4 and mean.min() > -0.1 and mean.max() == pytest.approx(1.0, abs=0.08)
    t, mean, used = average_event(vm, fs, ev.onset_s, post_ms=25.0)  # without the windows the pulse gets into the mean
    assert used == 5 and mean.min() < -2.0

    # closer to the pulse than the length of the detection template, an event cannot be detected (with or
    # without the windows): that stretch is not searched, and it is not counted as searched
    vm, windows = _mepps_and_a_pulse([0.20, 0.50, 0.80, 1.090, 1.40])
    assert len(detect_events(vm, fs, DetectionParams())) == 4
    found = detect_events(vm, fs, DetectionParams(), windows)
    assert np.allclose(found.onset_s, [0.20, 0.50, 0.80, 1.40], atol=0.0005)
    assert found.analysed_s == pytest.approx(2.0 - (0.044 + 0.015), abs=0.001)
