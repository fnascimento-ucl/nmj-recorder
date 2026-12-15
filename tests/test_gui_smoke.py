"""Drive the real windows end to end on the simulated rig (no display needed).

Set NMJREC_SHOTS to a folder to keep screenshots of each stage.
"""
import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402
from PySide6 import QtGui, QtWidgets  # noqa: E402

from nmjrec.config import default_rig  # noqa: E402
from nmjrec.gui import theme  # noqa: E402
from nmjrec.gui.main_window import MainWindow  # noqa: E402
from nmjrec.gui.review import ReviewWindow  # noqa: E402
from nmjrec.gui.rig_dialog import RigDialog  # noqa: E402
from nmjrec.storage import Recording  # noqa: E402

SHOTS = os.environ.get("NMJREC_SHOTS")


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def pump(app, seconds):
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        time.sleep(0.005)


def wait_idle(app, win, timeout=30):
    end = time.time() + timeout
    while win.engine.busy or win._mode != "idle":
        assert time.time() < end, "acquisition did not stop"
        app.processEvents()
        time.sleep(0.005)


def shot(widget, name):
    if SHOTS:
        Path(SHOTS).mkdir(parents=True, exist_ok=True)
        widget.grab().save(str(Path(SHOTS) / f"{name}.png"))


def test_acquire_and_review(app, tmp_path):
    rig = default_rig()
    rig.data_dir = str(tmp_path / "data")
    pal = theme.apply(app)
    win = MainWindow(rig, tmp_path / "rig_config.json", pal, autoconnect=False)
    win.ed_dir.setText(rig.data_dir)
    win.ed_animal.setText("m12")
    win.ed_muscle.setText("EDL")
    win.sp_window.setValue(4.0)
    win.show()
    win.connect_device()
    assert win.engine is not None and win.act_monitor.isEnabled()
    win.device.params.mepp_rate_hz = 4.0

    # monitor: nothing is written
    win.start_monitor()
    pump(app, 2.0)
    assert win._mode == "monitor" and win._filled > 0
    assert win.readouts["rmp"].text().endswith("mV")
    win.stop()
    wait_idle(app, win)
    assert not (tmp_path / "data").exists() or not list((tmp_path / "data").rglob("*.h5"))

    # gap-free MEPP recording with online detection
    win.start_record()
    pump(app, 6.0)
    assert win._mode == "recording" and "REC" in win.lbl_status.text()
    shot(win, "1_recording_mepps")
    win.stop()
    wait_idle(app, win)
    mepp_file = win.engine.last_file
    assert mepp_file.exists() and mepp_file.name == "SIM_m12_f01_MEPP_001.h5"
    assert len(win._ev_t) >= 5 and win._mepp_norm == pytest.approx(0.9, rel=0.3)

    # evoked protocol; quantal content appears online because MEPPs were just measured
    win._load_preset("Single EPP, 0.5 Hz")
    win.sp_nsweeps.setValue(4)
    win.sp_interval.setValue(0.4)
    win.run_protocol()
    pump(app, 1.0)
    wait_idle(app, win)
    shot(win, "2_protocol_epps")
    epp_file = win.engine.last_file
    assert epp_file.name == "SIM_m12_f01_EPP_001.h5"
    assert len(win._epp_amp) == 4 and all(a > 10 for a in win._epp_amp)
    qc = float(win.readouts["qc"].text().split()[0])
    assert 20 < qc < 70
    with Recording(epp_file) as rec:
        assert rec.n_sweeps == 4 and rec.meta["muscle"] == "EDL"

    # a train
    win._load_preset("Train 50 Hz, 1 s")
    win.sp_nsweeps.setValue(1)
    win.run_protocol()
    pump(app, 1.0)
    wait_idle(app, win)
    shot(win, "3_protocol_train")
    train_file = win.engine.last_file
    assert train_file.name == "SIM_m12_f01_TRAIN_001.h5"

    # review: MEPPs
    r1 = ReviewWindow(rig, pal, mepp_file)
    r1.show()
    r1.analyse()
    pump(app, 0.2)
    shot(r1, "4_review_mepps")
    assert r1.summary["n"] >= 5 and r1.table.rowCount() == r1.summary["n"]
    r1.save_results()
    r1.close()
    with Recording(mepp_file) as rec:
        cols, attrs = rec.load_table("mepp")
        assert len(cols["amplitude"]) == attrs["n"]

    # review: EPPs, taking the MEPP size from the analysed MEPP file
    r2 = ReviewWindow(rig, pal, epp_file)
    r2.show()
    r2.sp_mepp.setValue(float(attrs["amp_norm_mean"]))
    r2.analyse()
    pump(app, 0.2)
    shot(r2, "5_review_epps")
    assert 20 < r2.summary["quantal_content"] < 70
    assert "Quantal content" in r2.summary_box.toPlainText()
    r2.close()

    r3 = ReviewWindow(rig, pal, train_file)
    r3.show()
    r3.analyse()
    pump(app, 0.2)
    shot(r3, "6_review_train")
    assert r3.summary["plateau_ratio"] < 0.9  # the model depresses during a train
    r3.close()

    dlg = RigDialog(rig, win.device, win)
    dlg.show()
    pump(app, 0.1)
    shot(dlg, "7_rig_settings")
    assert dlg._read().to_dict() == rig.to_dict()
    dlg.close()

    win.close()
    assert win.device is None
    assert (tmp_path / "rig_config.json").exists()


def test_axis_numbers_stay_in_the_labelled_units(app):
    """pyqtgraph rescales once more when SI prefixes are switched off; seconds were drawn as milliseconds."""
    import pyqtgraph as pg

    pal = theme.apply(app)
    widget = pg.PlotWidget(axisItems=theme.axes())
    plot = widget.getPlotItem()
    plot.setXRange(-0.4, 0.4, padding=0)  # a range below 1 is what triggered the rescaling
    plot.setYRange(-0.04, 0.04, padding=0)
    theme.style_plot(plot, pal, left="Im (nA)", bottom="Time (s)")
    plot.setXRange(0.0, 6.0, padding=0)
    for name in ("bottom", "left"):
        axis = plot.getAxis(name)
        assert axis.autoSIPrefixScale == 1.0
        assert "0.001" not in axis.labelString() and "m" not in axis.labelUnitPrefix
    bottom = plot.getAxis("bottom")
    assert bottom.tickStrings([1.0, 2.0], bottom.autoSIPrefixScale * bottom.scale, 1.0) == ["1", "2"]
    theme.integer_x(plot, True)
    ticks = sorted(v for _, values in bottom.tickValues(0.0, 3.0, 400) for v in values)
    assert ticks == [0.0, 1.0, 2.0, 3.0]  # whole sweeps only, no 0.5 or 1.5
    widget.close()


def test_the_interface_is_pink(app):
    pal = theme.apply(app)
    window = app.palette().color(QtGui.QPalette.ColorRole.Window)
    assert window.name() == pal["chrome"]["window"]
    assert window.red() > window.blue() > window.green()  # pink: red above blue above green
    assert pal["surface"] in ("#ffffff", "#191919")  # the plots keep their neutral surface


def test_trying_the_simulator_does_not_change_the_saved_device(app, tmp_path):
    """Started with --sim on a rig PC: the settings file must still say the 1401 afterwards."""
    from nmjrec.config import RigConfig

    path = tmp_path / "rig_config.json"
    rig = default_rig()
    rig.device = "ced1401"
    rig.data_dir = str(tmp_path / "data")
    rig.save(path)

    rig = RigConfig.load(path)
    saved = rig.device
    rig.device = "sim"  # what --sim does
    win = MainWindow(rig, path, theme.apply(app), autoconnect=False, saved_device=saved)
    win.show()
    win.connect_device()
    assert "SIMULATED" in win.windowTitle()
    assert win._prefix().startswith("SIM_")
    win.close()
    assert RigConfig.load(path).device == "ced1401"


def _resistance_mohm(win):
    text = win.readouts["r"].text()
    assert "MΩ" in text, text
    return float(text.split()[0])


def test_live_resistance_readout(app, tmp_path):
    """The read-out follows current made on the amplifier, and current this program injects."""
    rig = default_rig()
    rig.data_dir = str(tmp_path / "data")
    win = MainWindow(rig, tmp_path / "rig_config.json", theme.apply(app), autoconnect=False)
    win.ed_dir.setText(rig.data_dir)
    win.ed_animal.setText("m12")
    win.show()
    win.connect_device()
    p = win.device.params
    p.mepp_rate_hz, p.electrode_mohm, p.input_mohm = 3.0, 15.0, 0.6

    # as delivered, no output of this program is wired to the amplifier's current command
    assert rig.current_output() is None and not win.cb_rtest.isEnabled()
    assert "Rig settings" in win.lbl_rtest.text()

    # no current, no resistance
    win.start_monitor()
    pump(app, 1.5)
    assert win.readouts["r"].text().startswith("—")

    # current steps made on the amplifier itself: electrode + fibre while the bridge is not balanced ...
    win.device.manual_pulse = (-0.5, 0.25, 0.05)  # -0.5 nA for 50 ms, four times a second
    pump(app, 2.5)
    assert _resistance_mohm(win) == pytest.approx(15.6, rel=0.03)
    assert "0.50 nA step" in win.readouts["r"].text()
    shot(win, "07_resistance_from_the_amplifier")
    # ... and the fibre alone once it is balanced: the read-out follows within a few seconds
    p.bridge_balance = 1.0
    pump(app, 4.5)
    assert _resistance_mohm(win) == pytest.approx(0.6, rel=0.08)
    # the current is switched off: the old value is not left standing as if it were current
    win.device.manual_pulse = None
    pump(app, 4.5)
    assert win.readouts["r"].text().startswith("—")
    win.stop()
    wait_idle(app, win)

    # the program's own test pulse, once its output is switched on in the rig settings
    p.bridge_balance = 0.0
    next(o for o in rig.outputs if o.name == "Current command").enabled = True
    win.device.apply_rig(rig)
    win._rebuild_plots()
    assert win.cb_rtest.isEnabled() and "DAC 1" in win.lbl_rtest.text()
    win.cb_rtest.setChecked(True)
    win.sp_r_amp.setValue(-1.0)
    win.sp_r_rate.setValue(5.0)
    win.start_monitor()
    pump(app, 3.0)
    assert _resistance_mohm(win) == pytest.approx(15.6, rel=0.03) and "1.00 nA step" in win.readouts["r"].text()
    shot(win, "08_resistance_test_pulse")
    win.stop()
    wait_idle(app, win)

    # recorded together with nerve stimulation: MEPPs are still counted, pulses and EPPs are not
    win.cb_stim.setChecked(True)
    win.sp_stim_rate.setValue(1.0)
    win.start_record()
    pump(app, 9.0)
    live_r = _resistance_mohm(win)
    n_live = len(win._ev_amp)
    win.stop()
    wait_idle(app, win)
    assert live_r == pytest.approx(15.6, rel=0.03)
    assert 5 <= n_live <= 45 and max(win._ev_amp) < 3.0  # 3 per second expected; no EPP, no 15 mV pulse edge
    path = win.engine.last_file
    with Recording(path) as rec:
        assert rec.stim_outputs == ["Nerve stim", "Current command"] and rec.current_output == "Current command"
        nerve, pulses = rec.stim_times(), rec.stim_times("Current command")
        assert 8 <= len(nerve) <= 10 and len(pulses) == 5 * len(nerve)  # five fit between two stimuli

    # a pulse the settings cannot measure is refused with the reason, not silently mis-measured
    win.sp_r_rate.setValue(20.0)
    win.sp_r_width.setValue(40.0)
    win.cb_stim.setChecked(False)
    warned = []
    win._warn = lambda title, text: warned.append(text)
    win.start_monitor()
    assert win._mode == "idle" and warned and "rest needed to measure it" in warned[0]
    win.sp_r_rate.setValue(5.0)
    win.sp_r_width.setValue(30.0)

    # review of that recording: resistance from the file, and the same exclusions as online
    review = ReviewWindow(rig, win.pal, path)
    review.show()
    assert review.r_summary["n"] >= 60 and review.r_summary["r_median_mohm"] == pytest.approx(15.6, rel=0.02)
    assert "Resistance: 15." in review.info.text()
    review.analyse()
    assert "Resistance: 15." in review.summary_box.toPlainText()
    s = review.summary
    assert s["r_steps"] == review.r_summary["n"] and abs(s["n"] - n_live) <= 4
    assert s["amp_mean"] < 1.5 and s["epp_n"] == len(nerve)
    # one second holds 5 pulses of 30 ms + 14 ms and one stimulus of 51 ms that are not searched,
    # each with the 15 ms before it in which the detection template would reach into it
    assert s["analysed_s"] == pytest.approx(rec_duration(path) * (1 - 5 * 0.059 - 0.066), rel=0.03)
    pump(app, 0.5)
    shot(review, "09_review_with_resistance")
    review.save_results()
    review.close()
    with Recording(path) as rec:
        cols, attrs = rec.load_table("resistance")
        assert len(cols["r_mohm"]) == attrs["n"] >= 60 and set(cols) == {"time_s", "di_na", "dv_mv", "r_mohm"}
        assert rec.load_table("mepp")[1]["r_median_mohm"] == pytest.approx(15.6, rel=0.02)

    # a current channel in units that are not a current cannot give megohms: the read-out says so
    rig.channels[1].units = "V"
    win._rebuild_plots()
    assert win._im is None and not win.cb_rtest.isEnabled() and "in nA" in win.lbl_rtest.text()
    win.start_monitor()
    pump(app, 1.0)
    assert win.readouts["r"].text() == "no current channel"
    win.stop()
    wait_idle(app, win)
    win.close()


def rec_duration(path):
    with Recording(path) as rec:
        return rec.duration_s


def test_resistance_during_a_protocol(app, tmp_path):
    """Current steps made on the amplifier during triggered sweeps are measured too."""
    rig = default_rig()
    rig.data_dir = str(tmp_path / "data")
    win = MainWindow(rig, tmp_path / "rig_config.json", theme.apply(app), autoconnect=False)
    win.ed_dir.setText(rig.data_dir)
    win.show()
    win.connect_device()
    win.device.manual_pulse = (0.4, 0.2, 0.04)  # in each 200 ms sweep: on at 50 ms, off at 90 ms
    win.sp_dur.setValue(200.0)
    win.sp_first.setValue(10.0)  # the stimulus, so the EPP is still under way when the current comes on
    win.sp_nsweeps.setValue(3)
    win.sp_interval.setValue(0.3)
    win.cb_save.setChecked(True)
    win.run_protocol()
    pump(app, 1.0)
    wait_idle(app, win)
    assert _resistance_mohm(win) == pytest.approx(15.6, rel=0.03) and "-0.40 nA step" in win.readouts["r"].text()
    review = ReviewWindow(rig, win.pal, win.engine.last_file)
    # one step per sweep: the one at 50 ms falls within the 50 ms after the stimulus and is not used
    assert review.r_summary["n"] == 3 and list(review.r_columns["sweep"]) == [0, 1, 2]
    assert review.r_columns["time_s"] == pytest.approx([0.09] * 3, abs=0.0005)
    assert len(review.steps.edges_s) == 6 and review.r_summary["r_median_mohm"] == pytest.approx(15.6, rel=0.03)
    assert set(review.r_columns) == {"sweep", "time_s", "di_na", "dv_mv", "r_mohm"}
    review.close()
    win.close()
