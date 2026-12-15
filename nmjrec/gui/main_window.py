"""Acquisition window: live traces, recording and stimulation controls, online read-outs."""
from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from .. import __version__
from ..analysis import (OnlineDetector, OnlineResistance, measure_epps, measure_steps, normalize_amplitude,
                        quantal_content_direct)
from ..config import RigConfig
from ..engine import DataBlock, Engine, SweepData
from ..hardware import DeviceError, create_device
from ..protocol import Protocol, PulseTrain, presets
from ..storage import next_recording_path
from . import theme
from .common import detection_params, epp_params, fmt, fmt_resistance, step_params, to_mv_na
from .theme import dspin, ispin

N_OLD_SWEEPS = 10
CUSTOM = "Custom"


class Bridge(QtCore.QObject):
    """Carries engine callbacks from the acquisition thread to the GUI thread."""

    block = QtCore.Signal(object)
    sweep = QtCore.Signal(object)
    state = QtCore.Signal(str, object)
    error = QtCore.Signal(str)

    def attach(self, engine: Engine) -> None:
        engine.on_block = self.block.emit
        engine.on_sweep = self.sweep.emit
        engine.on_state = self.state.emit
        engine.on_error = self.error.emit


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, rig: RigConfig, config_path: Path, pal: dict, autoconnect: bool = True,
                 saved_device: str | None = None):
        """``saved_device``: the device to keep in the settings file when this session was started on another
        one (``--sim``), so that trying the simulator never changes what the rig PC connects to next time."""
        super().__init__()
        self.rig, self.config_path, self.pal = rig, Path(config_path), pal
        self._saved_device = saved_device
        self.ui_path = self.config_path.with_name("ui_state.json")
        self.device = None
        self.engine: Engine | None = None
        self.bridge = Bridge()
        self.bridge.block.connect(self._on_block)
        self.bridge.sweep.connect(self._on_sweep)
        self.bridge.state.connect(self._on_state)
        self.bridge.error.connect(self._on_error)
        self.review_windows: list = []
        self._mode = "idle"
        self._plots: list[pg.PlotItem] = []
        self._curves: list[pg.PlotDataItem] = []
        self._old_curves: list[list[pg.PlotDataItem]] = []
        self._ring = np.zeros((0, 0), dtype=np.float32)
        self._wp = self._filled = 0
        self._t_now = 0.0
        self._dirty = False
        self._detector: OnlineDetector | None = None
        self._stim_cycle: tuple[float, float] | None = None  # (period, first stimulus) while recording
        self._ev_t: list[float] = []
        self._ev_peak: list[float] = []
        self._ev_amp: list[float] = []
        self._ev_norm: list[float] = []
        self._mepp_norm: float | None = None  # mean MEPP at the standard potential, this fibre
        self._sweeps: list[np.ndarray] = []
        self._epp_amp: list[float] = []
        self._epp_vm: list[float] = []
        self._proto: Protocol | None = None
        self._pending_stim: Protocol | None = None
        self._status_base = ""
        self._loading_preset = False
        self._im: int | None = None  # column of the current channel among the plotted channels
        self._r_units: tuple[float, float] | None = None  # channel units to mV and nA
        self._rmeter: OnlineResistance | None = None
        self._r_steps: deque[tuple[float, float, float]] = deque(maxlen=200)  # (time s, MOhm, nA)

        self.setWindowTitle(f"NMJ Recorder {__version__}")
        self.resize(1400, 860)
        self._build_ui()
        self._load_ui_state()
        self._rebuild_plots()
        self._set_state_ui("disconnected")

        self._draw_timer = QtCore.QTimer(self, interval=33)
        self._draw_timer.timeout.connect(self._redraw)
        self._draw_timer.start()
        self._stats_timer = QtCore.QTimer(self, interval=500)
        self._stats_timer.timeout.connect(self._update_stats)
        self._stats_timer.start()
        if autoconnect:
            QtCore.QTimer.singleShot(0, self.connect_device)

    # ================================================================ UI
    def _build_ui(self) -> None:
        tb = self.addToolBar("Acquisition")
        tb.setMovable(False)
        tb.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.cmb_device = QtWidgets.QComboBox()
        self.cmb_device.addItem("Simulated rig", "sim")
        self.cmb_device.addItem("CED 1401", "ced1401")
        self.cmb_device.setCurrentIndex(max(0, self.cmb_device.findData(self.rig.device)))
        tb.addWidget(self.cmb_device)
        self.act_connect = tb.addAction("Connect", self.toggle_connection)
        tb.addSeparator()
        self.act_monitor = tb.addAction("▶ Monitor", self.start_monitor)
        self.act_monitor.setToolTip("Show the signals without saving (impaling, checking the resting potential)")
        self.act_record = tb.addAction("● Record", self.start_record)
        self.act_record.setToolTip("Gap-free recording to a file: spontaneous MEPPs")
        self.act_protocol = tb.addAction("▶│ Run protocol", self.run_protocol)
        self.act_protocol.setToolTip("Triggered sweeps with nerve stimulation: EPPs")
        self.act_stop = tb.addAction("■ Stop", self.stop)
        self.act_note = tb.addAction("Note…", self.add_note)
        self.act_note.setToolTip("Write a time-stamped note into the recording (e.g. a drug application)")
        tb.addSeparator()
        tb.addAction("Review…", self.open_review)
        tb.addAction("Rig settings…", self.open_rig_settings)

        self.lbl_status = QtWidgets.QLabel("Not connected")
        self.lbl_status.setFont(theme.big_font(11))
        self.statusBar().addWidget(self.lbl_status, 1)
        self.lbl_device = QtWidgets.QLabel("")
        self.statusBar().addPermanentWidget(self.lbl_device)

        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        split.addWidget(self._build_controls())
        right = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.glw = pg.GraphicsLayoutWidget()
        right.addWidget(self.glw)
        right.addWidget(self._build_readouts())
        right.setStretchFactor(0, 3)
        right.setStretchFactor(1, 1)
        split.addWidget(right)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        self.setCentralWidget(split)

    def _build_controls(self) -> QtWidgets.QWidget:
        panel = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(panel)

        g = QtWidgets.QGroupBox("Experiment")
        f = QtWidgets.QFormLayout(g)
        self.ed_animal = QtWidgets.QLineEdit("prep1")
        self.ed_muscle = QtWidgets.QLineEdit()
        self.sp_fibre = ispin(1, 999, 1)
        self.sp_fibre.valueChanged.connect(self._new_fibre)
        self.ed_comment = QtWidgets.QLineEdit()
        self.ed_dir = QtWidgets.QLineEdit(self.rig.data_dir)
        browse = QtWidgets.QToolButton(text="…")
        browse.clicked.connect(self._browse_dir)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.ed_dir)
        row.addWidget(browse)
        f.addRow("Preparation ID", self.ed_animal)
        f.addRow("Muscle", self.ed_muscle)
        f.addRow("Fibre no.", self.sp_fibre)
        f.addRow("Comment", self.ed_comment)
        f.addRow("Data folder", row)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("Resistance")
        v = QtWidgets.QVBoxLayout(g)
        self.cb_rtest = QtWidgets.QCheckBox("Inject a test pulse (Monitor and Record)")
        self.sp_r_amp = dspin(-20.0, 20.0, -1.0, 0.1, 2, " nA")
        self.sp_r_width = dspin(5.0, 1000.0, 30.0, 5.0, 0, " ms")
        self.sp_r_rate = dspin(0.2, 20.0, 2.0, 1.0, 1, " Hz")
        self.sp_r_amp.setToolTip("Size of the current pulse. Negative = hyperpolarising.")
        self.sp_r_width.setToolTip("Length of the pulse. It must outlast the settling time set in "
                                   "Rig settings > Analysis.")
        self.sp_r_rate.setToolTip("Pulses per second.")
        row = QtWidgets.QHBoxLayout()
        for w in (self.sp_r_amp, self.sp_r_width, self.sp_r_rate):
            row.addWidget(w)
        self.lbl_rtest = QtWidgets.QLabel()
        self.lbl_rtest.setWordWrap(True)
        self.lbl_rtest.setStyleSheet(f"color: {self.pal['chrome']['text2']};")
        v.addWidget(self.cb_rtest)
        v.addLayout(row)
        v.addWidget(self.lbl_rtest)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("Spontaneous activity (MEPPs)")
        f = QtWidgets.QFormLayout(g)
        self.sp_window = dspin(0.5, 60.0, 5.0, 1.0, 1, " s")
        self.cb_detect = QtWidgets.QCheckBox("Detect MEPPs while acquiring")
        self.cb_detect.setChecked(True)
        self.sp_thresh = dspin(2.0, 12.0, self.rig.analysis.mepp_threshold, 0.5, 1)
        self.sp_thresh.setToolTip("Template-match criterion (fitted amplitude / standard error). 4 is the usual value.")
        self.cb_stim = QtWidgets.QCheckBox("Stimulate the nerve while recording")
        self.sp_stim_rate = dspin(0.05, 20.0, 0.5, 0.1, 2, " Hz")
        f.addRow("Display window", self.sp_window)
        f.addRow(self.cb_detect)
        f.addRow("Detection threshold", self.sp_thresh)
        f.addRow(self.cb_stim)
        f.addRow("Stimulus rate", self.sp_stim_rate)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("Evoked activity (EPPs)")
        f = QtWidgets.QFormLayout(g)
        self.cmb_preset = QtWidgets.QComboBox()
        self.cmb_preset.addItems(list(presets()) + [CUSTOM])
        self.cmb_preset.textActivated.connect(self._load_preset)
        self.sp_dur = dspin(10.0, 60000.0, 200.0, 50.0, 0, " ms")
        self.sp_nsweeps = ispin(1, 10000, 30)
        self.sp_interval = dspin(0.05, 600.0, 2.0, 0.5, 2, " s")
        self.sp_first = dspin(1.0, 10000.0, 50.0, 10.0, 1, " ms")
        self.sp_npulses = ispin(1, 5000, 1)
        self.sp_rate = dspin(0.1, 500.0, 50.0, 10.0, 1, " Hz")
        self.sp_width = dspin(0.05, 100.0, 0.5, 0.1, 2, " ms")
        self.sp_width.setToolTip("Width of the TTL pulse that triggers the stimulator. The stimulus itself "
                                 "(intensity, duration) is set on the stimulator.")
        self.cmb_trigger = QtWidgets.QComboBox()
        self.cmb_trigger.addItem("Internal (this program starts each sweep)", False)
        self.cmb_trigger.addItem("External (TTL on the 1401 Trigger input)", True)
        self.cb_save = QtWidgets.QCheckBox("Save sweeps to a file")
        self.cb_save.setChecked(True)
        f.addRow("Preset", self.cmb_preset)
        f.addRow("Sweep duration", self.sp_dur)
        f.addRow("Sweeps", self.sp_nsweeps)
        f.addRow("Sweep interval", self.sp_interval)
        f.addRow("First stimulus at", self.sp_first)
        f.addRow("Stimuli per sweep", self.sp_npulses)
        f.addRow("Train rate", self.sp_rate)
        f.addRow("Trigger pulse width", self.sp_width)
        f.addRow("Sweep start", self.cmb_trigger)
        f.addRow(self.cb_save)
        lay.addWidget(g)
        for w in (self.sp_dur, self.sp_nsweeps, self.sp_interval, self.sp_first, self.sp_npulses, self.sp_rate):
            w.valueChanged.connect(self._sync_preset)

        lay.addStretch(1)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        # the message log stays visible below the settings, however small the window
        self.log_box = QtWidgets.QPlainTextEdit(readOnly=True)
        self.log_box.setMaximumBlockCount(500)
        self.log_box.setPlaceholderText("Messages")
        self.log_box.setFixedHeight(110)
        side = QtWidgets.QWidget()
        col = QtWidgets.QVBoxLayout(side)
        col.setContentsMargins(0, 0, 0, 0)
        col.addWidget(scroll, 1)
        col.addWidget(self.log_box)
        side.setMinimumWidth(380)
        side.setMaximumWidth(460)
        return side

    def _build_readouts(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(w)
        grid = QtWidgets.QGridLayout()
        self.readouts: dict[str, QtWidgets.QLabel] = {}
        rows = [("rmp", "Resting potential"), ("noise", "Noise (r.m.s.)"), ("r", "Resistance"), ("mepp", "MEPPs"),
                ("mepp_amp", "MEPP amplitude"), ("epp", "EPP amplitude"), ("qc", "Quantal content")]
        for r, (key, title) in enumerate(rows):
            name = QtWidgets.QLabel(title)
            name.setStyleSheet(f"color: {self.pal['chrome']['text2']};")
            value = QtWidgets.QLabel("—")
            value.setFont(theme.big_font(15))
            value.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
            grid.addWidget(name, r, 0)
            grid.addWidget(value, r, 1)
            self.readouts[key] = value
        grid.setColumnMinimumWidth(1, 300)
        grid.setRowStretch(len(rows), 1)
        lay.addLayout(grid)
        self.trend = pg.PlotWidget(axisItems=theme.axes())
        theme.style_plot(self.trend.getPlotItem(), self.pal)
        self.trend_curve = self.trend.plot(pen=None, symbol="o", symbolSize=8, antialias=True,
                                           symbolBrush=theme.series_color(self.pal, 0),
                                           symbolPen=pg.mkPen(self.pal["surface"], width=1))
        lay.addWidget(self.trend, 1)
        return w

    def _rebuild_plots(self) -> None:
        """One stacked panel per enabled channel, sharing the time axis."""
        self.glw.clear()
        self._plots, self._curves, self._old_curves = [], [], []
        chans = self.rig.active_channels()
        for row, c in enumerate(chans):
            color = theme.series_color(self.pal, self.rig.channels.index(c))
            p = self.glw.addPlot(row=row, col=0, axisItems=theme.axes())
            theme.style_plot(p, self.pal, left=f"{c.name} ({c.units})",
                             bottom="Time relative to now (s)" if row == len(chans) - 1 else "")
            if row:
                p.setXLink(self._plots[0])
            faint = theme.faint_color(self.pal, self.rig.channels.index(c))
            old = [p.plot(pen=pg.mkPen(faint, width=1)) for _ in range(N_OLD_SWEEPS)]
            curve = p.plot(pen=pg.mkPen(color, width=1))
            curve.setDownsampling(auto=True, method="peak")
            curve.setClipToView(True)
            self._plots.append(p)
            self._curves.append(curve)
            self._old_curves.append(old)
        self._vm = next((i for i, c in enumerate(chans) if c.role == "vm"), 0)
        self._im = next((i for i, c in enumerate(chans) if c.role == "im"), None)
        self._r_units = None
        if self._im is not None and chans:
            self._r_units = to_mv_na(chans[self._vm].units, chans[self._im].units)
            if self._r_units is None:
                self._im = None  # a current channel that is not in amperes cannot give a resistance
        self._update_resistance_ui()
        self._stim_lines: list[pg.InfiniteLine] = []
        ink = pg.mkPen(self.pal["text"], width=1.5)
        self._markers = pg.ScatterPlotItem(size=9, symbol="t", pen=ink, brush=None)
        if self._plots:
            self._plots[self._vm].addItem(self._markers)

    # ============================================================ helpers
    def log(self, text: str) -> None:
        self.log_box.appendPlainText(f"{time.strftime('%H:%M:%S')}  {text}")

    def _warn(self, title: str, text: str) -> None:
        self.log(text)
        QtWidgets.QMessageBox.warning(self, title, text)

    def _browse_dir(self) -> None:
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Data folder", self.ed_dir.text())
        if d:
            self.ed_dir.setText(d)

    def _prefix(self) -> str:
        sim = "SIM_" if self.rig.device == "sim" else ""  # simulated data can never pass for a real recording
        return f"{sim}{self.ed_animal.text().strip() or 'prep'}_f{self.sp_fibre.value():02d}"

    def _meta(self) -> dict:
        return dict(preparation=self.ed_animal.text().strip(), muscle=self.ed_muscle.text().strip(),
                    fibre=self.sp_fibre.value(), comment=self.ed_comment.text().strip())

    def _stim_output(self) -> str | None:
        out = self.rig.nerve_output()  # never the current command: that one drives the amplifier
        return out.name if out else None

    def _update_resistance_ui(self) -> None:
        """Say what the resistance read-out can use on this rig; enable the test pulse if it is wired."""
        cur, a = self.rig.current_output(), self.rig.analysis
        self.sp_r_width.setMinimum(float(np.ceil(a.r_settle_ms + a.r_average_ms + 2.0)))
        for w in (self.cb_rtest, self.sp_r_amp, self.sp_r_width, self.sp_r_rate):
            w.setEnabled(cur is not None and self._im is not None)
        if self._im is None:
            self.cb_rtest.setChecked(False)
            self.lbl_rtest.setText("Resistance needs the amplifier's current output recorded: in Rig settings "
                                   "give one input channel the role im, in nA (and the potential in mV).")
        elif cur is None:
            self.cb_rtest.setChecked(False)
            self.lbl_rtest.setText("The read-out follows every current step made on the amplifier. For a pulse "
                                   "from this program, switch on the Current command output in Rig settings.")
        else:
            self.lbl_rtest.setText(f"Pulse on DAC {cur.dac} ({cur.units_per_volt:g} nA per volt). The read-out "
                                   "also follows current steps made on the amplifier.")
        if "r" in getattr(self, "readouts", {}):
            self.readouts["r"].setToolTip(
                "Change in potential divided by change in current at each current step.\n"
                "Electrode in the bath: electrode resistance. In a fibre with the bridge balanced: input "
                "resistance.\nIn a fibre with the bridge not balanced: the sum of the two.")

    def _new_fibre(self) -> None:
        self._mepp_norm = None
        self.readouts["qc"].setText("—")
        self.readouts["mepp_amp"].setText("—")

    def _load_preset(self, name: str) -> None:
        p = presets().get(name)
        if p is None:
            return
        t = p.trains[0]
        self._loading_preset = True
        try:
            self.sp_dur.setValue(p.sweep_duration_s * 1e3)
            self.sp_nsweeps.setValue(p.n_sweeps)
            self.sp_interval.setValue(p.sweep_interval_s)
            self.sp_first.setValue(t.start_s * 1e3)
            self.sp_npulses.setValue(t.n_pulses)
            self.sp_rate.setValue(t.rate_hz)
        finally:
            self._loading_preset = False
        self._sync_preset()

    def _matching_preset(self) -> str | None:
        """Name of the preset the timing fields currently describe, if any."""
        n = self.sp_npulses.value()
        for name, p in presets().items():
            t = p.trains[0]
            same = (abs(p.sweep_duration_s * 1e3 - self.sp_dur.value()) < 0.5
                    and p.n_sweeps == self.sp_nsweeps.value()
                    and abs(p.sweep_interval_s - self.sp_interval.value()) < 0.005
                    and abs(t.start_s * 1e3 - self.sp_first.value()) < 0.05
                    and t.n_pulses == n
                    and (n == 1 or abs(t.rate_hz - self.sp_rate.value()) < 0.05))
            if same:
                return name
        return None

    def _sync_preset(self, *_) -> None:
        if self._loading_preset:
            return
        self.cmb_preset.setCurrentText(self._matching_preset() or CUSTOM)

    def _protocol_name(self) -> str:
        name = self._matching_preset()
        if name:
            return name
        n, rate = self.sp_npulses.value(), self.sp_rate.value()
        every = f"every {self.sp_interval.value():g} s"
        if n == 1:
            return f"Single stimulus, {every}"
        if n == 2:
            return f"Paired pulse, {1e3 / rate:g} ms, {every}"
        return f"Train of {n} at {rate:g} Hz, {every}"

    def _protocol_from_ui(self) -> Protocol:
        out = self._stim_output()
        trains = [] if out is None else [PulseTrain(out, start_s=self.sp_first.value() * 1e-3,
                                                    n_pulses=self.sp_npulses.value(), rate_hz=self.sp_rate.value(),
                                                    width_s=self.sp_width.value() * 1e-3)]
        return Protocol(name=self._protocol_name(), sweep_duration_s=self.sp_dur.value() * 1e-3,
                        n_sweeps=self.sp_nsweeps.value(), sweep_interval_s=self.sp_interval.value(), trains=trains,
                        external_trigger=bool(self.cmb_trigger.currentData()))

    def _load_ui_state(self) -> None:
        try:
            s = json.loads(self.ui_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        self.ed_animal.setText(s.get("preparation", self.ed_animal.text()))
        self.ed_muscle.setText(s.get("muscle", ""))
        self.sp_fibre.setValue(int(s.get("fibre", 1)))
        self.sp_window.setValue(float(s.get("window_s", 5.0)))

    def _save_ui_state(self) -> None:
        self.rig.data_dir = self.ed_dir.text().strip() or self.rig.data_dir
        try:
            used = self.rig.device
            if self._saved_device is not None and used == "sim":
                self.rig.device = self._saved_device
            self.rig.save(self.config_path)
            self.rig.device = used
            self.ui_path.write_text(json.dumps({**self._meta(), "window_s": self.sp_window.value()}, indent=2),
                                    encoding="utf-8")
        except OSError as exc:
            self.log(f"Could not save the settings: {exc}")

    # ======================================================== connection
    def toggle_connection(self) -> None:
        if self.device is None:
            self.connect_device()
        else:
            self.disconnect_device()

    def connect_device(self) -> None:
        if self.device is not None:
            return
        self.rig.device = self.cmb_device.currentData()
        try:
            dev = create_device(self.rig)
            dev.open()
        except DeviceError as exc:
            self._warn("Could not connect", str(exc))
            return
        self.device = dev
        info = dev.info
        if self.rig.device == "ced1401":  # the unit knows its own ranges
            self.rig.adc_range_v, self.rig.dac_range_v = info.adc_range_v, info.dac_range_v
        self.engine = Engine(dev, self.rig)
        self.bridge.attach(self.engine)
        serial = f", s/n {info.serial}" if info.serial else ""
        self.lbl_device.setText(f"{info.name}{serial} · {info.n_adc} ADC, {info.n_dac} DAC · "
                                f"±{info.adc_range_v:g} V · {self.rig.sample_rate_hz / 1e3:g} kHz")
        self.log(f"Connected: {info.name}{serial}")
        if self.rig.device == "sim":
            self.setWindowTitle(f"NMJ Recorder {__version__} — SIMULATED RIG, no hardware")
            self.log("Simulated rig: the signals are computed, not recorded. Files are named SIM_...")
        self._set_state_ui("idle")

    def disconnect_device(self) -> None:
        if self.engine is not None and self.engine.busy:
            self.engine.stop()
        if self.device is not None:
            try:
                self.device.close()
            except DeviceError as exc:
                self.log(str(exc))
        self.device = self.engine = None
        self.setWindowTitle(f"NMJ Recorder {__version__}")
        self.lbl_device.setText("")
        self._set_state_ui("disconnected")

    def _set_state_ui(self, state: str) -> None:
        connected = state != "disconnected"
        idle = state == "idle"
        self.act_connect.setText("Disconnect" if connected else "Connect")
        self.act_connect.setEnabled(not connected or idle)
        self.cmb_device.setEnabled(not connected)
        for a in (self.act_monitor, self.act_record, self.act_protocol):
            a.setEnabled(idle)
        self.act_stop.setEnabled(connected and not idle)
        self.act_note.setEnabled(state in ("recording", "protocol"))
        text, color = {
            "disconnected": ("Not connected", self.pal["chrome"]["text2"]),
            "idle": ("Idle", self.pal["text"]),
            "monitor": ("▶ Monitoring — not saving", self.pal["text"]),
            "recording": ("● REC", self.pal["chrome"]["critical"]),
            "protocol": ("● Protocol running", self.pal["chrome"]["critical"]),
        }[state]
        self._status_base = text
        self.lbl_status.setText(text)
        self.lbl_status.setStyleSheet(f"color: {color};")

    # ========================================================== commands
    def _start(self, fn, *args, **kwargs) -> bool:
        if self.engine is None:
            return False
        self.rig.data_dir = self.ed_dir.text().strip() or self.rig.data_dir
        try:
            fn(*args, **kwargs)
            return True
        except (DeviceError, OSError, ValueError) as exc:
            self._warn("Could not start", str(exc))
            return False

    def _continuous_outputs(self, nerve: bool) -> Protocol | None:
        """One period of what the outputs do during gap-free acquisition: nerve stimuli and/or test pulses.

        The period repeats on the interface's clock. Test pulses are kept clear of the nerve stimulus and
        of each other, so that the EPP is undisturbed and every current step can be measured.
        """
        nerve_out = self.rig.nerve_output() if nerve and self.cb_stim.isChecked() else None
        cur = self.rig.current_output() if self.cb_rtest.isChecked() and self._im is not None else None
        if nerve_out is None and cur is None:
            return None
        a = self.rig.analysis
        amp, width, rate = self.sp_r_amp.value(), self.sp_r_width.value() * 1e-3, self.sp_r_rate.value()
        rest = (a.r_settle_ms + a.r_average_ms + 3.0) * 1e-3  # needed between one current step and the next
        if cur is not None:
            limit = self.device.info.dac_range_v * cur.units_per_volt if self.device is not None else np.inf
            if abs(amp) < a.r_min_step_na:
                raise ValueError(f"The test pulse must be at least {a.r_min_step_na:g} nA to be measured.")
            if abs(amp) > limit:
                raise ValueError(f"DAC {cur.dac} can command at most {limit:g} nA "
                                 f"({cur.units_per_volt:g} nA per volt).")
            if 1.0 / rate < width + rest:
                raise ValueError(f"A {width * 1e3:.0f} ms test pulse at {rate:g} Hz leaves less than the "
                                 f"{rest * 1e3:.0f} ms of rest needed to measure it. Shorten it or lower the rate.")
        if nerve_out is None:
            return Protocol("Resistance test", sweep_duration_s=1.0 / rate,
                            trains=[PulseTrain(cur.name, start_s=0.002, width_s=width, amplitude=amp)])
        period = 1.0 / self.sp_stim_rate.value()
        t_stim = min(0.05, period / 4)
        trains = [PulseTrain(nerve_out.name, start_s=t_stim, width_s=self.sp_width.value() * 1e-3)]
        if cur is None:
            return Protocol("Continuous stimulation", sweep_duration_s=period, trains=trains)
        first = t_stim + 0.06  # after the EPP has decayed
        room = period - first - width - rest
        if room < 0:
            raise ValueError("At this stimulus rate there is no room for a test pulse between two stimuli.")
        trains.append(PulseTrain(cur.name, start_s=first, n_pulses=int(room * rate) + 1, rate_hz=rate,
                                 width_s=width, amplitude=amp))
        return Protocol("Continuous stimulation with resistance test", sweep_duration_s=period, trains=trains)

    def _start_continuous(self, record: bool) -> None:
        if self.engine is None:
            return
        try:
            stim = self._continuous_outputs(nerve=record)
        except ValueError as exc:
            self._warn("Could not start", str(exc))
            return
        path, meta = None, None
        if record:
            path = next_recording_path(self.ed_dir.text().strip() or self.rig.data_dir, self._prefix(), "MEPP")
            meta = self._meta()
        self._pending_stim = stim
        cur = self.rig.current_output()
        if self._start(self.engine.start_continuous, path, meta=meta, stim=stim) and stim is not None \
                and cur is not None and any(t.output == cur.name for t in stim.trains):
            self.log(f"Test pulse {self.sp_r_amp.value():+.2f} nA, {self.sp_r_width.value():.0f} ms, "
                     f"{self.sp_r_rate.value():g} per second, on DAC {cur.dac}")

    def start_monitor(self) -> None:
        self._start_continuous(record=False)

    def start_record(self) -> None:
        self._start_continuous(record=True)

    def run_protocol(self) -> None:
        proto = self._protocol_from_ui()
        n = self.sp_npulses.value()
        tag = "EPP" if n == 1 else ("PP" if n == 2 else "TRAIN")
        path = None
        if self.cb_save.isChecked():
            path = next_recording_path(self.ed_dir.text().strip() or self.rig.data_dir, self._prefix(), tag)
        self._proto = proto
        self._start(self.engine.start_protocol, proto, path, meta=self._meta())

    def stop(self) -> None:
        if self.engine is not None:
            self.engine.stop(wait=False)

    def add_note(self) -> None:
        if self.engine is None or not self.engine.busy:
            return
        text, ok = QtWidgets.QInputDialog.getText(self, "Note", "Note to store in the recording:")
        if ok and text.strip():
            t = self.engine.add_note(text.strip())
            self.log(f"Note at {t:.1f} s: {text.strip()}")

    def open_review(self, path: str | None = None) -> None:
        from .review import ReviewWindow

        if not path:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open recording", self.ed_dir.text(),
                                                            "NMJ recordings (*.h5)")
        if not path:
            return
        try:
            w = ReviewWindow(self.rig, self.pal, path)
        except (OSError, ValueError, KeyError) as exc:
            self._warn("Could not open the recording", str(exc))
            return
        self.review_windows.append(w)
        w.show()

    def open_rig_settings(self) -> None:
        from .rig_dialog import RigDialog

        if self.engine is not None and self.engine.busy:
            self._warn("Rig settings", "Stop the acquisition before changing the rig settings.")
            return
        dlg = RigDialog(self.rig, self.device, self)
        if dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            new = dlg.result_config()
            new.device, new.data_dir = self.rig.device, self.rig.data_dir
            self.rig = new
            if self.engine is not None:
                self.engine.rig = new
            if hasattr(self.device, "apply_rig"):
                self.device.apply_rig(new)
            self.sp_thresh.setValue(new.analysis.mepp_threshold)
            self._rebuild_plots()
            self._save_ui_state()
            self.log("Rig settings saved.")

    # ===================================================== engine events
    def _on_state(self, state: str, info: dict) -> None:
        previous, self._mode = self._mode, state
        self._set_state_ui(state)
        if state in ("monitor", "recording"):
            self._begin_continuous(info, self._pending_stim)
            self._pending_stim = None
        elif state == "protocol":
            self._begin_protocol()
        if info.get("file") and state != "idle":
            self.log(f"Recording to {info['file']}")
        if state == "idle":
            if info.get("file"):
                size = f"{info['duration_s']:.1f} s" if "duration_s" in info else f"{info.get('sweeps', 0)} sweep{'' if info.get('sweeps', 0) == 1 else 's'}"
                self.log(f"Saved {Path(info['file']).name} ({size})")
            if previous == "protocol" and info.get("sweeps", 0) < info.get("requested", 0):
                self.log(f"Protocol stopped after {info.get('sweeps', 0)} of {info['requested']} sweeps.")

    def _on_error(self, message: str) -> None:
        self.log("ERROR: " + message)
        self.statusBar().showMessage(message, 15000)
        if self._mode == "idle":
            QtWidgets.QMessageBox.critical(self, "Acquisition stopped", message)

    # ----------------------------------------------------- continuous mode
    def _begin_continuous(self, info: dict, stim: Protocol | None) -> None:
        fs = info["fs"]
        n = max(100, int(self.sp_window.value() * fs))
        self._ring = np.zeros((n, len(self._curves)), dtype=np.float32)
        self._wp = self._filled = 0
        self._t_now = 0.0
        self._ev_t, self._ev_peak, self._ev_amp, self._ev_norm = [], [], [], []
        self._detector = None
        if self.cb_detect.isChecked():
            self._detector = OnlineDetector(fs, detection_params(self.rig, self.sp_thresh.value()))
        self._stim_cycle = None
        nerve = self.rig.nerve_output()
        if stim is not None and nerve is not None and len(stim.stim_times(fs, nerve.name)):
            first = float(stim.stim_times(fs, nerve.name)[0]) + self.rig.dac_latency_s
            self._stim_cycle = (stim.n_samples(fs) / fs, first)
        self._rmeter = OnlineResistance(fs, step_params(self.rig)) if self._im is not None else None
        self._r_steps.clear()
        self.readouts["r"].setText("—" if self._rmeter else "no current channel")
        self._clear_sweep_items()
        for p in self._plots:
            p.setXRange(-self.sp_window.value(), 0.0, padding=0)
            p.enableAutoRange(axis="y")
        self._plots[-1].getAxis("bottom").setLabel("Time relative to now (s)", color=self.pal["text"])
        theme.style_plot(self.trend.getPlotItem(), self.pal, left="MEPP amplitude (mV)", bottom="Time (s)")
        theme.integer_x(self.trend.getPlotItem(), False)
        self.trend_curve.setData([], [])
        self.readouts["mepp"].setText("0" if self._detector else "off")

    def _on_block(self, block: DataBlock) -> None:
        d, n_ring = block.data, len(self._ring)
        if self._mode not in ("monitor", "recording") or d.shape[1] != self._ring.shape[1]:
            return
        n = len(d)
        if n >= n_ring:
            self._ring[:] = d[-n_ring:]
            self._wp, self._filled = 0, n_ring
        else:
            end = self._wp + n
            if end <= n_ring:
                self._ring[self._wp:end] = d
            else:
                k = n_ring - self._wp
                self._ring[self._wp:] = d[:k]
                self._ring[:end - n_ring] = d[k:]
            self._wp = end % n_ring
            self._filled = min(n_ring, self._filled + n)
        self._t_now = block.t0 + n / self.engine.fs
        self._dirty = True
        if self._rmeter is not None:
            kv, ki = self._r_units
            steps = self._rmeter.feed(d[:, self._vm] * kv, d[:, self._im] * ki)
            steps = steps.clear_of(self._stim_windows(), self._rmeter.prm)  # not during an evoked response
            self._r_steps.extend(zip(steps.time_s.tolist(), steps.r_mohm.tolist(), steps.di_na.tolist()))
        if self._detector is not None:
            self._collect_events(self._detector.feed(d[:, self._vm], self._not_searched()))

    def _stim_windows(self) -> list[tuple[float, float]]:
        """The evoked responses of the last few seconds: from 1 ms before each nerve stimulus to 50 ms after."""
        if self._stim_cycle is None:
            return []
        period, first = self._stim_cycle
        k = np.arange(np.floor((self._t_now - 4.0 - first) / period), np.ceil((self._t_now - first) / period) + 1)
        return [(t - 0.001, t + 0.05) for t in first + k * period]

    def _not_searched(self) -> list[tuple[float, float]]:
        """Recent stretches where MEPPs are not looked for: evoked responses, current steps and pulses."""
        windows = self._stim_windows()
        if self._rmeter is not None:
            windows += self._rmeter.windows(self._t_now - 4.0, after_s=(self.rig.analysis.r_settle_ms + 2.0) * 1e-3)
        return windows

    def _collect_events(self, ev) -> None:
        if len(ev) == 0:
            return
        a = self.rig.analysis
        norm = normalize_amplitude(ev.amplitude, ev.baseline, a.standard_rmp_mv, a.reversal_mv)
        self._ev_t.extend(ev.peak_s)
        self._ev_peak.extend(ev.baseline + ev.amplitude)
        self._ev_amp.extend(ev.amplitude)
        self._ev_norm.extend(norm)
        if self._ev_norm:
            self._mepp_norm = float(np.mean(self._ev_norm))
        self.trend_curve.setData(self._ev_t, self._ev_amp)

    def _ordered(self) -> np.ndarray:
        if self._filled < len(self._ring):
            return self._ring[:self._filled]
        return np.concatenate((self._ring[self._wp:], self._ring[:self._wp]))

    def _redraw(self) -> None:
        if not self._dirty or self._mode not in ("monitor", "recording") or self.engine is None:
            return
        self._dirty = False
        data = self._ordered()
        x = (np.arange(len(data)) - len(data)) / self.engine.fs
        for i, curve in enumerate(self._curves):
            curve.setData(x, data[:, i])
        window = len(self._ring) / self.engine.fs
        t = np.asarray(self._ev_t[-400:])
        y = np.asarray(self._ev_peak[-400:])
        visible = t > self._t_now - window
        self._markers.setData(x=t[visible] - self._t_now, y=y[visible] + 0.15)

    def _update_stats(self) -> None:
        if self.engine is None or self._mode == "idle":
            return
        elapsed = self.engine.elapsed_s
        clock = f"{int(elapsed // 60):02d}:{elapsed % 60:04.1f}"
        name = f"   {self.engine.last_file.name}" if self._mode in ("recording", "protocol") and self.engine.last_file else ""
        self.lbl_status.setText(f"{self._status_base}   {clock}{name}")
        if self._mode not in ("monitor", "recording") or self._filled == 0:
            return
        fs = self.engine.fs
        vm = self._ordered()[-int(0.5 * fs):, self._vm].astype(float)
        med = float(np.median(vm))
        self.readouts["rmp"].setText(fmt(med, 1, "mV"))
        self.readouts["noise"].setText(fmt(1.4826 * float(np.median(np.abs(vm - med))), 3, "mV"))
        if self._rmeter is not None:
            recent = [s for s in self._r_steps if s[0] > self._t_now - 3.0][-8:]
            if recent:  # median of the latest steps; nothing older than 3 s is shown as the present value
                self.readouts["r"].setText(f"{fmt_resistance(float(np.median([s[1] for s in recent])))}  "
                                           f"({recent[-1][2]:+.2f} nA step)")
            else:
                self.readouts["r"].setText("—  (no current step)")
        if self._detector is not None:
            n, dur = len(self._ev_t), self._detector.total_s
            rate = f" · {n / dur:.2f} Hz" if dur > 1 else ""
            self.readouts["mepp"].setText(f"{n}{rate}")
            if n:
                a = self.rig.analysis
                self.readouts["mepp_amp"].setText(
                    f"{np.mean(self._ev_amp):.2f} mV  ({self._mepp_norm:.2f} at {a.standard_rmp_mv:g} mV)")

    # ------------------------------------------------------- protocol mode
    def _clear_sweep_items(self) -> None:
        for old in self._old_curves:
            for c in old:
                c.setData([], [])
        for line in self._stim_lines:
            self._plots[self._vm].removeItem(line)
        self._stim_lines = []
        self._markers.setData(x=[], y=[])

    def _begin_protocol(self) -> None:
        self._sweeps, self._epp_amp, self._epp_vm = [], [], []
        self._clear_sweep_items()
        for curve in self._curves:
            curve.setData([], [])
        p = self._proto
        for plot in self._plots:
            plot.setXRange(0.0, p.sweep_duration_s * 1e3, padding=0)
            plot.enableAutoRange(axis="y")
        self._plots[-1].getAxis("bottom").setLabel("Time in sweep (ms)", color=self.pal["text"])
        pen = pg.mkPen(self.pal["text2"], width=1, style=QtCore.Qt.PenStyle.DashLine)
        stim = p.stim_times(self.engine.fs) + self.rig.dac_latency_s
        for t in stim[:200]:
            line = pg.InfiniteLine(t * 1e3, angle=90, pen=pen, movable=False)
            self._plots[self._vm].addItem(line)
            self._stim_lines.append(line)
        train = len(stim) > 2
        theme.style_plot(self.trend.getPlotItem(), self.pal, left="EPP amplitude (mV)",
                         bottom="Stimulus number in the train" if train else "Sweep")
        theme.integer_x(self.trend.getPlotItem(), True)
        self.trend_curve.setData([], [])
        self.readouts["epp"].setText("—")
        self.readouts["r"].setText("—")

    def _on_sweep(self, sw: SweepData) -> None:
        if self._mode != "protocol":
            return
        fs = self.engine.fs
        t_ms = np.arange(len(sw.data)) / fs * 1e3
        self._sweeps.append(sw.data)
        recent = self._sweeps[-(N_OLD_SWEEPS + 1):-1]
        for i, curve in enumerate(self._curves):
            curve.setData(t_ms, sw.data[:, i])
            for k, old in enumerate(self._old_curves[i]):
                if k < len(recent):
                    old.setData(t_ms, recent[k][:, i])
                else:
                    old.setData([], [])
        self._sweeps = self._sweeps[-(N_OLD_SWEEPS + 1):]
        self.lbl_status.setText(f"{self._status_base}   sweep {sw.index + 1} of {sw.n_total}")
        if self._im is not None:  # current steps made on the amplifier during the sweep
            kv, ki = self._r_units
            steps = measure_steps(sw.data[:, self._vm] * kv, sw.data[:, self._im] * ki, fs, step_params(self.rig))
            steps = steps.clear_of([(t - 0.001, t + 0.05) for t in sw.stim_s], step_params(self.rig))
            if len(steps):
                self.readouts["r"].setText(f"{fmt_resistance(float(np.median(steps.r_mohm)))}  "
                                           f"({steps.di_na[-1]:+.2f} nA step)")
        if len(sw.stim_s) == 0:
            return
        tab = measure_epps(sw.data[:, self._vm].astype(float), fs, sw.stim_s, epp_params(self.rig), sweep=sw.index)
        self._markers.setData(x=tab.peak_s * 1e3, y=tab.baseline + tab.amplitude + 0.3)
        self.readouts["rmp"].setText(fmt(float(tab.rmp[0]), 1, "mV"))
        self._epp_amp.append(float(tab.amplitude[0]))
        self._epp_vm.append(float(tab.baseline[0]))
        text = f"{tab.amplitude[0]:.2f} mV"
        if len(tab) == 2:
            text += f" · 2nd/1st {tab.amplitude[1] / tab.amplitude[0]:.2f}"
        elif len(tab) > 2:
            text += f" · last/1st {tab.amplitude[-1] / tab.amplitude[0]:.2f}"
        self.readouts["epp"].setText(text)
        if len(tab) > 2:
            self.trend_curve.setData(np.arange(1, len(tab) + 1), tab.amplitude)
        else:
            self.trend_curve.setData(np.arange(1, len(self._epp_amp) + 1), self._epp_amp)
        if self._mepp_norm:
            a = self.rig.analysis
            qc = quantal_content_direct(np.array(self._epp_amp), np.array(self._epp_vm), self._mepp_norm,
                                        a.standard_rmp_mv, a.reversal_mv, a.nls_factor)
            self.readouts["qc"].setText(f"{fmt(qc['quantal_content'], 1)}  (n = {qc['n']} "
                                        f"EPP{'' if qc['n'] == 1 else 's'}, "
                                        f"MEPP {self._mepp_norm:.2f} mV)")

    # ============================================================== close
    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        if self.engine is not None and self.engine.state in ("recording", "protocol"):
            answer = QtWidgets.QMessageBox.question(self, "Recording in progress",
                                                    "A recording is running. Stop it and close?")
            if answer != QtWidgets.QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        self._save_ui_state()
        self.disconnect_device()
        for w in self.review_windows:
            w.close()
        event.accept()
