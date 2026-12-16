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
    """The read-out follows current steps made on the amplifier; this program injects none."""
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
    assert rig.current_output() is None and not hasattr(win, "cb_rtest")  # no test-pulse controls any more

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

    # a current channel in units that are not a current cannot give megohms: the read-out says so
    rig.channels[1].units = "V"
    win._rebuild_plots()
    assert win._im is None and "in nA" in win.readouts["r"].toolTip()
    win.start_monitor()
    pump(app, 1.0)
    assert win.readouts["r"].text() == "no current channel"
    win.stop()
    wait_idle(app, win)
    win.close()


def test_time_runs_on_from_the_start_of_the_run(app, tmp_path):
    """The time axis starts at 0 when the run starts and keeps counting; the window follows the newest data."""
    rig = default_rig()
    rig.data_dir = str(tmp_path / "data")
    win = MainWindow(rig, tmp_path / "rig_config.json", theme.apply(app), autoconnect=False)
    win.ed_dir.setText(rig.data_dir)
    win.sp_window.setValue(1.0)
    win.show()
    win.connect_device()
    win.device.params.mepp_rate_hz = 8.0
    assert "from the start" in win._plots[-1].getAxis("bottom").labelText
    win.start_record()
    pump(app, 0.4)
    (x0, x1), _ = win._plots[0].viewRange()
    assert x0 == pytest.approx(0.0, abs=1e-6) and x1 == pytest.approx(1.0, abs=1e-6)  # not yet a full window
    assert win._curves[0].xData[0] == pytest.approx(0.0, abs=1e-3)
    pump(app, 2.6)
    win._redraw()
    (x0, x1), _ = win._plots[0].viewRange()
    x = win._curves[0].xData
    assert x1 > 2.0 and x1 - x0 == pytest.approx(1.0, abs=1e-6) and x1 == pytest.approx(win._t_now, abs=0.2)
    assert x[-1] == pytest.approx(win._t_now, abs=0.05) and x[-1] - x[0] == pytest.approx(1.0, abs=0.01)
    assert all(x0 <= t <= x1 for t in win._markers.getData()[0])  # MEPP markers sit at their own times
    for p in win._plots[1:]:
        assert p.viewRange()[0] == pytest.approx([x0, x1], abs=1e-6)
    shot(win, "10_time_from_start")
    win.stop()
    wait_idle(app, win)
    # a new run starts again from 0
    win.start_monitor()
    pump(app, 0.3)
    assert win._plots[0].viewRange()[0][0] == pytest.approx(0.0, abs=1e-6)
    win.stop()
    wait_idle(app, win)
    win.close()


def test_a_protocol_shows_and_saves_the_potential_only(app, tmp_path):
    """Run protocol leaves the current channel out; Monitor and Record bring it back."""
    pyabf = pytest.importorskip("pyabf")
    rig = default_rig()
    rig.data_dir = str(tmp_path / "data")
    win = MainWindow(rig, tmp_path / "rig_config.json", theme.apply(app), autoconnect=False)
    win.ed_dir.setText(rig.data_dir)
    win.show()
    win.connect_device()
    assert len(win._plots) == 2 and win.cb_abf.isChecked()
    win.sp_dur.setValue(200.0)
    win.sp_nsweeps.setValue(3)
    win.sp_interval.setValue(0.3)
    win.run_protocol()
    pump(app, 1.0)
    wait_idle(app, win)
    assert len(win._plots) == 1 and win._plot_chans == ["Vm"] and win._im is None
    assert win.readouts["r"].text() == "—" and len(win._epp_amp) == 3
    shot(win, "11_protocol_potential_only")
    path = win.engine.last_file
    with Recording(path) as rec:
        assert [c["name"] for c in rec.channels] == ["Vm"] and rec.n_sweeps == 3
    abf = pyabf.ABF(str(path.with_suffix(".abf")))
    assert abf.channelCount == 1 and abf.sweepCount == 3
    assert any("EPP_001.h5 and" in line and "EPP_001.abf" in line for line in win.log_box.toPlainText().splitlines())
    review = ReviewWindow(rig, win.pal, path)  # a file without a current channel opens and analyses
    review.show()
    review.analyse()
    assert review.summary["n_sweeps"] == 3 and not review.r_summary.get("n")
    review.close()

    win.cb_abf.setChecked(False)
    win.start_record()
    pump(app, 1.0)
    assert len(win._plots) == 2 and win._plot_chans == ["Vm", "Im"] and win._im == 1
    win.stop()
    wait_idle(app, win)
    assert win.engine.last_file.exists() and not win.engine.last_file.with_suffix(".abf").exists()
    win.close()
    from nmjrec.config import RigConfig
    assert RigConfig.load(tmp_path / "rig_config.json").save_abf is False  # the choice is remembered


def test_quantal_content_is_not_shown_when_it_cannot_be_right(app, tmp_path):
    """Near 0 mV (electrode in the bath, model cell) the driving-force scaling is meaningless: its sign
    followed the noise and the quantal content came out negative. It now says why there is no number."""
    rig = default_rig()
    rig.data_dir = str(tmp_path / "data")
    win = MainWindow(rig, tmp_path / "rig_config.json", theme.apply(app), autoconnect=False)
    win.ed_dir.setText(rig.data_dir)
    win.show()
    win.connect_device()
    win.sp_nsweeps.setValue(2)
    win.sp_interval.setValue(0.3)

    # no MEPPs measured for this fibre: nothing to divide by
    win.run_protocol()
    pump(app, 0.5)
    wait_idle(app, win)
    assert win.readouts["qc"].text().startswith("—") and "Record first" in win.readouts["qc"].text()

    # MEPPs from a recording: a number, and the read-out says which MEPPs it used
    win.device.params.mepp_rate_hz = 6.0
    win.start_record()
    pump(app, 4.0)
    win.stop()
    wait_idle(app, win)
    mepp_file = win.engine.last_file.name
    win.run_protocol()
    pump(app, 0.5)
    wait_idle(app, win)
    assert 20 < float(win.readouts["qc"].text().split()[0]) < 70
    tip = win.readouts["qc"].toolTip()
    assert "not taken from these sweeps" in tip and mepp_file in tip

    # the same EPPs with the potential at +0.3 mV, as on the bench
    win._epp_vm = [0.3] * len(win._epp_vm)
    win._mode = "protocol"
    from nmjrec.engine import SweepData
    import numpy as np
    sw = SweepData(0, 1, 0.0, np.full((4000, 1), 0.3, dtype=np.float32), np.array([0.05]))
    win._on_sweep(sw)
    win._mode = "idle"
    assert win.readouts["qc"].text().startswith("—") and "too close to 0 mV" in win.readouts["qc"].text()
    win.close()
