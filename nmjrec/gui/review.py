"""Review window: MEPP detection, EPP measurement and quantal content for one recording."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..analysis import (EPPTable, Steps, average_event, correct_nls, detect_events, exclusion_windows, measure_epps,
                        measure_steps, normalize_amplitude, summarize_steps,
                        quantal_content_direct, quantal_content_failures, summarize_events)
from ..config import RigConfig
from ..storage import Recording
from . import theme
from .common import detection_params, epp_params, fmt, resistance_lines, step_params, to_mv_na, write_csv
from .theme import dspin

MAX_TABLE_ROWS = 3000
MAX_SWEEPS_DRAWN = 100


class ReviewWindow(QtWidgets.QMainWindow):
    def __init__(self, rig: RigConfig, pal: dict, path: str | Path):
        super().__init__()
        self.rig, self.pal = rig, pal
        self.rec = Recording(path)
        self.fs = self.rec.fs
        self.columns: dict[str, np.ndarray] = {}
        self.summary: dict = {}
        self.kind = "mepp" if self.rec.mode == "continuous" else "epp"
        self.setWindowTitle(f"Review — {self.rec.path.name}")
        self.resize(1300, 820)
        self._build_ui()
        self._load_data()

    # ================================================================ UI
    def _build_ui(self) -> None:
        tb = self.addToolBar("Review")
        tb.setMovable(False)
        tb.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextOnly)
        tb.addAction("Analyse", self.analyse)
        self.act_save = tb.addAction("Save results in the recording", self.save_results)
        self.act_csv = tb.addAction("Export CSV…", self.export_csv)
        self.act_save.setEnabled(False)
        self.act_csv.setEnabled(False)

        a = self.rig.analysis
        left = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(left)
        self.info = QtWidgets.QLabel()
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.info)

        if self.kind == "mepp":
            g = QtWidgets.QGroupBox("MEPP detection")
            f = QtWidgets.QFormLayout(g)
            self.sp_thresh = dspin(2.0, 12.0, a.mepp_threshold, 0.5, 1)
            self.sp_rise = dspin(0.05, 10.0, a.mepp_rise_ms, 0.1, 2, " ms")
            self.sp_decay = dspin(0.2, 50.0, a.mepp_decay_ms, 0.5, 2, " ms")
            self.sp_min = dspin(0.0, 10.0, a.mepp_min_amp_mv, 0.05, 2, " mV")
            self.sp_max = dspin(0.1, 50.0, a.mepp_max_amp_mv, 0.5, 2, " mV")
            f.addRow("Threshold", self.sp_thresh)
            f.addRow("Template rise", self.sp_rise)
            f.addRow("Template decay", self.sp_decay)
            f.addRow("Smallest amplitude", self.sp_min)
            f.addRow("Largest amplitude", self.sp_max)
            lay.addWidget(g)
        else:
            g = QtWidgets.QGroupBox("EPP measurement")
            f = QtWidgets.QFormLayout(g)
            self.sp_blank = dspin(0.0, 10.0, a.epp_blank_ms, 0.1, 2, " ms")
            self.sp_search = dspin(1.0, 200.0, a.epp_search_ms, 1.0, 1, " ms")
            self.sp_base = dspin(0.2, 50.0, a.epp_baseline_ms, 0.5, 1, " ms")
            f.addRow("Artefact blanking", self.sp_blank)
            f.addRow("Peak search window", self.sp_search)
            f.addRow("Baseline window", self.sp_base)
            lay.addWidget(g)

        g = QtWidgets.QGroupBox("Quantal content")
        f = QtWidgets.QFormLayout(g)
        self.sp_mepp = dspin(0.0, 20.0, 0.0, 0.05, 3, " mV")
        self.sp_mepp.setToolTip(f"Mean MEPP amplitude normalised to {a.standard_rmp_mv:g} mV, from the same fibre.")
        self.sp_mepp.setSpecialValueText("not set")
        btn = QtWidgets.QPushButton("From a MEPP recording…")
        btn.clicked.connect(self._mepp_from_file)
        f.addRow(f"MEPP at {a.standard_rmp_mv:g} mV", self.sp_mepp)
        f.addRow(btn)
        g.setVisible(self.kind == "epp" or len(self.rec.stim_times()) > 0)
        self.qc_group = g
        lay.addWidget(g)

        self.summary_box = QtWidgets.QPlainTextEdit(readOnly=True)
        self.summary_box.setPlaceholderText("Press Analyse.")
        lay.addWidget(self.summary_box, 1)
        left.setMinimumWidth(340)
        left.setMaximumWidth(420)

        self.glw = pg.GraphicsLayoutWidget()
        self.p_trace = self.glw.addPlot(row=0, col=0, colspan=2, axisItems=theme.axes())
        self.p_a = self.glw.addPlot(row=1, col=0, axisItems=theme.axes())
        self.p_b = self.glw.addPlot(row=1, col=1, axisItems=theme.axes())
        self.glw.ci.layout.setRowStretchFactor(0, 3)
        self.glw.ci.layout.setRowStretchFactor(1, 2)
        self.table = QtWidgets.QTableWidget()
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        right = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        right.addWidget(self.glw)
        right.addWidget(self.table)
        right.setStretchFactor(0, 3)
        right.setStretchFactor(1, 1)
        right.setSizes([600, 230])
        self.table.setMinimumHeight(150)
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        split.addWidget(left)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        self.setCentralWidget(split)
        self.readout = QtWidgets.QLabel("")
        self.statusBar().addWidget(self.readout)
        self._mouse = pg.SignalProxy(self.p_trace.scene().sigMouseMoved, rateLimit=30, slot=self._on_mouse)

    # ============================================================== data
    def _load_data(self) -> None:
        rec, pal = self.rec, self.pal
        vm_i = rec.channel_index("vm")
        self.vm_units = rec.channels[vm_i]["units"]
        blue = theme.series_color(pal, 0)
        m = rec.meta
        who = " · ".join(str(x) for x in (m.get("preparation"), m.get("muscle"),
                                              f"fibre {m['fibre']}" if m.get("fibre") else None) if x)
        lines = [f"<b>{rec.path.name}</b>", rec.created.replace("T", " "), who]
        self.stim = rec.stim_times()
        if rec.mode == "continuous":
            self.vm = rec.read(vm_i)
            lines.append(f"Continuous, {rec.duration_s:.1f} s at {self.fs / 1e3:g} kHz")
            if len(self.stim):
                lines.append(f"{len(self.stim)} nerve stimuli")
            theme.style_plot(self.p_trace, pal, left=f"Vm ({self.vm_units})", bottom="Time (s)")
            curve = self.p_trace.plot(np.arange(len(self.vm)) / self.fs, self.vm, pen=pg.mkPen(blue, width=1))
            curve.setDownsampling(auto=True, method="peak")
            curve.setClipToView(True)
            self._x_scale = 1.0
        else:
            self.sweeps = rec.read_sweeps(vm_i)
            n_sw, n = self.sweeps.shape
            lines.append(f"{n_sw} sweeps of {n / self.fs * 1e3:.0f} ms at {self.fs / 1e3:g} kHz")
            k = len(self.stim)
            lines.append(f"Protocol: {rec.protocol.get('name', '')} ({k} {'stimulus' if k == 1 else 'stimuli'} per sweep)")
            theme.style_plot(self.p_trace, pal, left=f"Vm ({self.vm_units})", bottom="Time in sweep (ms)")
            t_ms = np.arange(n) / self.fs * 1e3
            step = max(1, n_sw // MAX_SWEEPS_DRAWN)
            if n_sw == 1:
                self.p_trace.plot(t_ms, self.sweeps[0], pen=pg.mkPen(blue, width=1))
            else:  # every sweep faintly, their mean on top
                for s in self.sweeps[::step]:
                    self.p_trace.plot(t_ms, s, pen=pg.mkPen(pal["faint"], width=1))
                self.p_trace.plot(t_ms, self.sweeps.mean(axis=0), pen=pg.mkPen(pal["text"], width=1.5), antialias=True)
            self._x_scale = 1e3
        self._load_resistance()
        lines += [x for x in resistance_lines(self.r_summary) if x]
        if len(self.stim) <= 300:
            pen = pg.mkPen(pal["text2"], width=1, style=QtCore.Qt.PenStyle.DashLine)
            for t in self.stim:
                self.p_trace.addItem(pg.InfiniteLine(t * self._x_scale, angle=90, pen=pen, movable=False))
        notes = rec.notes
        if notes:
            lines.append("Notes: " + "; ".join(f"{t:.1f} s {txt}" for t, txt in notes[:8]))
        if m.get("comment"):
            lines.append(m["comment"])
        self.info.setText("<br>".join(x for x in lines if x))
        self.markers = pg.ScatterPlotItem(size=9, symbol="t", pen=pg.mkPen(pal["text"], width=1.5), brush=None)
        self.p_trace.addItem(self.markers)
        theme.style_plot(self.p_a, pal)
        theme.style_plot(self.p_b, pal)
        saved = rec.load_table(self.kind)
        if saved and self.kind == "epp" and "mepp_amp" in saved[1]:
            self.sp_mepp.setValue(float(saved[1]["mepp_amp"]))

    def _load_resistance(self) -> None:
        """Resistance at every current step in the recording (none if no current channel was recorded)."""
        rec = self.rec
        self.steps, self.r_columns, self.r_summary = Steps(), {}, {"n": 0}
        im_i = next((i for i, c in enumerate(rec.channels) if c["role"] == "im"), None)
        units = to_mv_na(self.vm_units, rec.channels[im_i]["units"]) if im_i is not None else None
        if units is None:
            return
        kv, ki = units
        prm = step_params(self.rig)
        evoked = [(t - 0.001, t + 0.05) for t in self.stim]  # a step during an EPP is not used
        if rec.mode == "continuous":
            self.steps = measure_steps(self.vm * kv, rec.read(im_i) * ki, self.fs, prm).clear_of(evoked, prm)
            self.r_columns = self.steps.columns()
        else:
            parts = [measure_steps(v * kv, i * ki, self.fs, prm).clear_of(evoked, prm)
                     for v, i in zip(self.sweeps, rec.read_sweeps(im_i))]
            self.steps = Steps(*(np.concatenate([getattr(p, k) for p in parts])
                                 for k in ("time_s", "di_na", "dv_mv", "r_mohm", "edges_s", "edges_na")))
            sweep = np.concatenate([np.full(len(p), k) for k, p in enumerate(parts)])
            self.r_columns = {"sweep": sweep, **self.steps.columns()}
        self.r_summary = summarize_steps(self.steps)

    def _on_mouse(self, event) -> None:
        pos = event[0]
        if self.p_trace.sceneBoundingRect().contains(pos):
            pt = self.p_trace.vb.mapSceneToView(pos)
            unit = "s" if self._x_scale == 1.0 else "ms"
            self.readout.setText(f"t = {pt.x():.4f} {unit}    Vm = {pt.y():.2f} {self.vm_units}")

    # ========================================================== analysis
    def analyse(self) -> None:
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            if self.kind == "mepp":
                self._analyse_mepps()
            else:
                self._analyse_epps()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Analysis", str(exc))
            return
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self._fill_table()
        self.act_save.setEnabled(True)
        self.act_csv.setEnabled(True)

    def _bar_chart(self, plot: pg.PlotItem, values: np.ndarray, xlabel: str) -> None:
        plot.clear()
        theme.style_plot(plot, self.pal, left="Count", bottom=xlabel)
        theme.integer_x(plot, True, "left")
        values = values[np.isfinite(values)]
        if len(values) < 2:
            return
        counts, edges = np.histogram(values, bins=int(np.clip(2 * np.sqrt(len(values)), 8, 50)))
        width = edges[1] - edges[0]
        plot.addItem(pg.BarGraphItem(x=edges[:-1] + width / 2, height=counts, width=0.9 * width,
                                     brush=theme.series_color(self.pal, 0), pen=pg.mkPen(self.pal["surface"])))

    def _analyse_mepps(self) -> None:
        a = self.rig.analysis
        prm = detection_params(self.rig, self.sp_thresh.value())
        prm.rise_ms, prm.decay_ms = self.sp_rise.value(), self.sp_decay.value()
        prm.min_amp, prm.max_amp = self.sp_min.value(), self.sp_max.value()
        exclude = [(t - 0.001, t + 0.05) for t in self.stim]
        # not while current is being stepped or pulsed either (see exclusion_windows)
        exclude += exclusion_windows(self.steps.edges_s, self.steps.edges_na, after_s=(a.r_settle_ms + 2.0) * 1e-3)
        ev = detect_events(self.vm, self.fs, prm, exclude)
        s = summarize_events(ev, a.standard_rmp_mv, a.reversal_mv)
        norm = normalize_amplitude(ev.amplitude, ev.baseline, a.standard_rmp_mv, a.reversal_mv) if len(ev) else ev.amplitude
        self.columns = {**ev.columns(), "amplitude_norm": norm}
        self.summary = {k: v for k, v in s.items()}
        self.markers.setData(x=ev.peak_s, y=ev.baseline + ev.amplitude + 0.15)
        self._bar_chart(self.p_a, ev.amplitude, "MEPP amplitude (mV)")
        self.p_b.clear()
        theme.style_plot(self.p_b, self.pal, left="Mean MEPP (mV)", bottom="Time from onset (ms)")
        theme.integer_x(self.p_b, False, "left")
        if len(ev):
            t, mean, used = average_event(self.vm, self.fs, ev.onset_s, exclude=exclude)
            self.p_b.plot(t, mean, pen=pg.mkPen(theme.series_color(self.pal, 0), width=2), antialias=True)
        text = [f"MEPPs: {s['n']} in {s['analysed_s']:.1f} s searched"]
        if s["n"]:
            text += [
                f"Frequency: {s['frequency_hz']:.3f} Hz",
                f"Amplitude: {s['amp_mean']:.3f} ± {fmt(s['amp_sd'], 3)} mV (SD), median {s['amp_median']:.3f}, "
                f"CV {fmt(s['amp_cv'], 2)}",
                f"Amplitude at {a.standard_rmp_mv:g} mV: {s['amp_norm_mean']:.3f} ± {fmt(s['amp_norm_sd'], 3)} mV",
                f"Rise time 10-90 %: {fmt(s['rise_ms_mean'], 2)} ms",
                f"Decay time constant: {fmt(s['decay_ms_mean'], 2)} ms",
                f"Half-width: {fmt(s['halfwidth_ms_mean'], 2)} ms",
                f"Resting potential: {s['rmp_mean']:.1f} mV",
            ]
        if len(self.stim) and s["n"]:
            epp = measure_epps(self.vm, self.fs, self.stim, epp_params(self.rig))
            ok = np.isfinite(epp.amplitude)
            qc = quantal_content_direct(epp.amplitude[ok], epp.baseline[ok], s["amp_norm_mean"], a.standard_rmp_mv,
                                        a.reversal_mv, a.nls_factor)
            self.summary.update(epp_n=int(ok.sum()), epp_mean=qc["epp_raw_mean"],
                                epp_corrected_mean=qc["epp_corrected_mean"], quantal_content=qc["quantal_content"])
            text += ["", f"EPPs in this recording: {int(ok.sum())}",
                     f"Amplitude: {qc['epp_raw_mean']:.2f} mV; corrected and normalised {qc['epp_corrected_mean']:.2f} mV",
                     f"Quantal content (direct): {fmt(qc['quantal_content'], 1)}"]
        self._add_resistance(text)
        self.summary_box.setPlainText("\n".join(text))

    def _add_resistance(self, text: list[str]) -> None:
        """Resistance of the recording into the results, when current steps were made."""
        if self.r_summary.get("n"):
            self.summary.update(r_median_mohm=self.r_summary["r_median_mohm"], r_steps=self.r_summary["n"])
            text += resistance_lines(self.r_summary)

    def _analyse_epps(self) -> None:
        a = self.rig.analysis
        prm = epp_params(self.rig)
        prm.blank_ms, prm.search_ms, prm.baseline_ms = self.sp_blank.value(), self.sp_search.value(), self.sp_base.value()
        if len(self.stim) == 0:
            raise ValueError("This recording has no stimulus times, so EPPs cannot be located.")
        tab = EPPTable.concat([measure_epps(s, self.fs, self.stim, prm, sweep=i) for i, s in enumerate(self.sweeps)])
        nls = correct_nls(tab.amplitude, tab.baseline, a.reversal_mv, a.nls_factor)
        corrected = normalize_amplitude(nls, tab.baseline, a.standard_rmp_mv, a.reversal_mv)
        self.columns = {**tab.columns(), "amplitude_corrected": corrected}
        first = tab.of_pulse(0)
        n_pulse = int(tab.pulse.max()) + 1
        amp = first.amplitude[np.isfinite(first.amplitude)]
        sd = float(np.std(amp, ddof=1)) if len(amp) > 1 else float("nan")
        self.summary = dict(n_sweeps=len(first), rmp_mean=float(np.nanmean(first.rmp)), epp_mean=float(np.mean(amp)),
                            epp_sd=sd, epp_cv=sd / float(np.mean(amp)),
                            latency_ms=float(np.nanmean(first.latency_ms)), rise_ms=float(np.nanmean(first.rise_ms)))
        text = [f"Sweeps: {len(first)}; stimuli per sweep: {n_pulse}",
                f"Resting potential: {self.summary['rmp_mean']:.1f} ± {fmt(float(np.nanstd(first.rmp)), 1)} mV",
                (f"EPP (1st stimulus): {np.mean(amp):.2f} ± {fmt(sd, 2)} mV (SD), CV {fmt(sd / np.mean(amp), 3)}"
                 if len(amp) > 1 else f"EPP (1st stimulus): {np.mean(amp):.2f} mV (one sweep)"),
                f"Latency (stimulus to 10 %): {fmt(self.summary['latency_ms'], 2)} ms",
                f"Rise time 10-90 %: {fmt(self.summary['rise_ms'], 2)} ms"]
        if n_pulse == 1:
            text.append(f"Decay time constant: {fmt(float(np.nanmean(first.decay_ms)), 2)} ms")

        mean_by_pulse = np.array([np.nanmean(tab.of_pulse(k).amplitude) for k in range(n_pulse)])
        sd_by_pulse = np.array([np.nanstd(tab.of_pulse(k).amplitude) for k in range(n_pulse)])
        if n_pulse >= 2:
            self.summary["ratio_2_1"] = float(mean_by_pulse[1] / mean_by_pulse[0])
            text.append(f"2nd / 1st EPP: {self.summary['ratio_2_1']:.3f}")
        if n_pulse > 2:
            tail = mean_by_pulse[-min(10, n_pulse // 2):].mean()
            self.summary["plateau_ratio"] = float(tail / mean_by_pulse[0])
            text.append(f"End of train / 1st EPP: {self.summary['plateau_ratio']:.3f}")

        mepp = self.sp_mepp.value()
        if mepp > 0:
            qc = quantal_content_direct(first.amplitude, first.baseline, mepp, a.standard_rmp_mv, a.reversal_mv,
                                        a.nls_factor)
            self.summary.update(mepp_amp=mepp, epp_corrected_mean=qc["epp_corrected_mean"],
                                quantal_content=qc["quantal_content"])
            text += ["", f"MEPP at {a.standard_rmp_mv:g} mV: {mepp:.3f} mV",
                     f"EPP corrected for non-linear summation, at {a.standard_rmp_mv:g} mV: "
                     f"{qc['epp_corrected_mean']:.2f} mV",
                     f"Quantal content (direct): {fmt(qc['quantal_content'], 1)}"]
            fails = int(np.sum(first.amplitude < 0.4 * mepp))
            if fails:
                m_f = quantal_content_failures(len(first), fails)
                self.summary.update(failures=fails, quantal_content_failures=m_f)
                text.append(f"Failures: {fails} of {len(first)}; quantal content (failures): {fmt(m_f, 2)}")
        else:
            text += ["", "Set the MEPP amplitude to obtain the quantal content."]
        self._add_resistance(text)
        self.summary_box.setPlainText("\n".join(text))

        keep = tab.sweep == (len(self.sweeps) - 1)
        self.markers.setData(x=tab.peak_s[keep] * 1e3, y=(tab.baseline + tab.amplitude)[keep] + 0.3)
        blue = theme.series_color(self.pal, 0)
        dots = dict(pen=pg.mkPen(blue, width=2), symbol="o", symbolSize=8, symbolBrush=blue,
                    symbolPen=pg.mkPen(self.pal["surface"], width=1), antialias=True)
        self.p_a.clear()
        theme.style_plot(self.p_a, self.pal, left="EPP amplitude, 1st stimulus (mV)", bottom="Sweep")
        theme.integer_x(self.p_a, True)
        theme.integer_x(self.p_b, n_pulse > 1)
        self.p_a.plot(first.sweep + 1, first.amplitude, **dots)
        if n_pulse > 1:
            self.p_b.clear()
            theme.style_plot(self.p_b, self.pal, left="Mean EPP amplitude (mV)", bottom="Stimulus number")
            theme.integer_x(self.p_b, False, "left")
            x = np.arange(1, n_pulse + 1)
            if len(first) > 1:
                self.p_b.addItem(pg.ErrorBarItem(x=x, y=mean_by_pulse, height=2 * sd_by_pulse, beam=0.3,
                                                 pen=pg.mkPen(self.pal["text2"])))
            self.p_b.plot(x, mean_by_pulse, **dots)
        else:
            self._bar_chart(self.p_b, first.amplitude, "EPP amplitude (mV)")

    def _fill_table(self) -> None:
        names = list(self.columns)
        n = len(next(iter(self.columns.values()))) if names else 0
        shown = min(n, MAX_TABLE_ROWS)
        self.table.setColumnCount(len(names))
        self.table.setHorizontalHeaderLabels(names)
        self.table.setRowCount(shown)
        for c, name in enumerate(names):
            col = np.asarray(self.columns[name])
            for r in range(shown):
                v = col[r]
                text = str(int(v)) if col.dtype.kind in "ib" else f"{v:.4g}"
                self.table.setItem(r, c, QtWidgets.QTableWidgetItem(text))
        if n > shown:
            self.statusBar().showMessage(f"Table shows the first {shown} of {n} rows; the CSV export has all.", 10000)

    # ============================================================ actions
    def _mepp_from_file(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "MEPP recording of the same fibre",
                                                        str(self.rec.path.parent), "NMJ recordings (*.h5)")
        if not path:
            return
        a = self.rig.analysis
        try:
            with Recording(path) as rec:
                saved = rec.load_table("mepp")
                if saved and "amp_norm_mean" in saved[1]:
                    value, n = float(saved[1]["amp_norm_mean"]), int(saved[1].get("n", 0))
                elif rec.mode == "continuous":
                    stim = rec.stim_times()
                    ev = detect_events(rec.read("vm"), rec.fs, detection_params(self.rig),
                                       [(t - 0.001, t + 0.05) for t in stim])
                    s = summarize_events(ev, a.standard_rmp_mv, a.reversal_mv)
                    value, n = s.get("amp_norm_mean", 0.0), s["n"]
                else:
                    raise ValueError("That file is a sweep recording, not a continuous MEPP recording.")
        except (OSError, ValueError, KeyError) as exc:
            QtWidgets.QMessageBox.warning(self, "MEPP recording", str(exc))
            return
        if not n:
            QtWidgets.QMessageBox.warning(self, "MEPP recording", "No MEPPs were found in that recording.")
            return
        self.sp_mepp.setValue(value)
        self.statusBar().showMessage(f"MEPP amplitude {value:.3f} mV from {n} events in {Path(path).name}", 15000)
        if self.columns:
            self.analyse()

    def save_results(self) -> None:
        path = self.rec.path
        attrs = {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
                 for k, v in self.summary.items()}
        self.rec.close()
        try:
            with Recording(path, writable=True) as rec:
                rec.save_table(self.kind, self.columns, attrs)
                if self.r_summary.get("n"):
                    rec.save_table("resistance", self.r_columns, self.r_summary)
        except OSError as exc:
            QtWidgets.QMessageBox.warning(self, "Save results", f"Could not write to the recording: {exc}")
        finally:
            self.rec = Recording(path)
        self.statusBar().showMessage(f"Results stored in {path.name} under /analysis/{self.kind}", 10000)

    def export_csv(self) -> None:
        default = self.rec.path.with_name(f"{self.rec.path.stem}_{self.kind}.csv")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export CSV", str(default), "CSV (*.csv)")
        if not path:
            return
        try:
            write_csv(path, self.columns)
        except OSError as exc:
            QtWidgets.QMessageBox.warning(self, "Export CSV", str(exc))
            return
        self.statusBar().showMessage(f"Exported {Path(path).name}", 10000)

    def closeEvent(self, event) -> None:
        self.rec.close()
        event.accept()
