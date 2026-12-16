"""Rig settings: inputs, outputs, analysis conventions and the CED 1401 library."""
from __future__ import annotations

import copy

from PySide6 import QtCore, QtWidgets

from ..config import AnalysisConfig, CEDConfig, ChannelConfig, OutputConfig, RigConfig, default_rig
from ..hardware import DeviceError
from ..tools.latency import measure_dac_latency
from .theme import dspin

CH_COLS = ["On", "Name", "ADC input", "Units", "Volts per unit", "Role", "Offset"]
OUT_COLS = ["On", "Name", "DAC", "Kind", "Units", "Units per volt", "TTL high (V)"]


def _check_item(on: bool) -> QtWidgets.QTableWidgetItem:
    item = QtWidgets.QTableWidgetItem()
    item.setFlags(QtCore.Qt.ItemFlag.ItemIsUserCheckable | QtCore.Qt.ItemFlag.ItemIsEnabled)
    item.setCheckState(QtCore.Qt.CheckState.Checked if on else QtCore.Qt.CheckState.Unchecked)
    return item


def _combo(options: list[str], current: str) -> QtWidgets.QComboBox:
    c = QtWidgets.QComboBox()
    c.addItems(options)
    c.setCurrentText(current)
    return c


class RigDialog(QtWidgets.QDialog):
    def __init__(self, rig: RigConfig, device=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Rig settings")
        self.resize(820, 620)
        self.rig = copy.deepcopy(rig)
        self.device = device
        self._result: RigConfig | None = None
        tabs = QtWidgets.QTabWidget()
        tabs.addTab(self._io_tab(), "Inputs and outputs")
        tabs.addTab(self._analysis_tab(), "Analysis")
        tabs.addTab(self._ced_tab(), "CED 1401")
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                             | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        defaults = buttons.addButton("Axoclamp-2B defaults", QtWidgets.QDialogButtonBox.ButtonRole.ResetRole)
        defaults.clicked.connect(self._defaults)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(tabs)
        lay.addWidget(buttons)
        self._fill_tables()

    # ---- tabs ----------------------------------------------------------
    def _io_tab(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        form = QtWidgets.QFormLayout()
        self.sp_rate = dspin(0.1, 500.0, self.rig.sample_rate_hz / 1e3, 5.0, 3, " kHz")
        form.addRow("Sample rate per channel", self.sp_rate)
        lay.addLayout(form)

        lay.addWidget(QtWidgets.QLabel("Input channels"))
        self.tbl_ch = QtWidgets.QTableWidget(0, len(CH_COLS))
        self.tbl_ch.setHorizontalHeaderLabels(CH_COLS)
        self.tbl_ch.horizontalHeader().setStretchLastSection(True)
        lay.addWidget(self.tbl_ch)
        hint = QtWidgets.QLabel(
            "Volts per unit is the amplifier output scaling. Axoclamp-2B: the 10 Vm output gives 10 mV per mV "
            "= 0.010 V/mV; the Im output gives 10/H mV per nA = 0.100 V/nA with the \u00d70.1 headstage. "
            "One channel must have the role vm.")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        row = QtWidgets.QHBoxLayout()
        add = QtWidgets.QPushButton("Add channel")
        add.clicked.connect(lambda: self._add_channel(ChannelConfig("Aux", self.tbl_ch.rowCount(), "V", 1.0)))
        rem = QtWidgets.QPushButton("Remove selected")
        rem.clicked.connect(lambda: self.tbl_ch.removeRow(self.tbl_ch.currentRow()))
        row.addWidget(add)
        row.addWidget(rem)
        row.addStretch(1)
        lay.addLayout(row)

        lay.addWidget(QtWidgets.QLabel("Outputs"))
        self.tbl_out = QtWidgets.QTableWidget(0, len(OUT_COLS))
        self.tbl_out.setHorizontalHeaderLabels(OUT_COLS)
        self.tbl_out.horizontalHeader().setStretchLastSection(True)
        self.tbl_out.setColumnWidth(0, 60)
        self.tbl_out.setColumnWidth(1, 190)  # room for "Current command"
        lay.addWidget(self.tbl_out)
        hint = QtWidgets.QLabel(
            "A ttl output triggers the nerve stimulator. An analog output in nA is the amplifier's current "
            "command, used for the resistance test pulse: wire it to EXT. ME1 COMMAND and enable it here. "
            "Axoclamp-2B: 10 \u00d7 H nA per volt = 1 nA/V with the \u00d70.1 headstage.")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        row = QtWidgets.QHBoxLayout()
        add = QtWidgets.QPushButton("Add output")
        add.clicked.connect(lambda: self._add_output(OutputConfig("Output", self.tbl_out.rowCount())))
        rem = QtWidgets.QPushButton("Remove selected")
        rem.clicked.connect(lambda: self.tbl_out.removeRow(self.tbl_out.currentRow()))
        row.addWidget(add)
        row.addWidget(rem)
        row.addStretch(1)
        self.sp_latency = dspin(-10000.0, 10000.0, self.rig.dac_latency_s * 1e6, 1.0, 1, " \u00b5s")
        measure = QtWidgets.QPushButton("Measure\u2026")
        measure.setToolTip("Needs a BNC cable from the DAC output to a spare ADC input.")
        measure.clicked.connect(self._measure_latency)
        row.addWidget(QtWidgets.QLabel("DAC-to-ADC delay"))
        row.addWidget(self.sp_latency)
        row.addWidget(measure)
        lay.addLayout(row)
        return w

    def _analysis_tab(self) -> QtWidgets.QWidget:
        a = self.rig.analysis
        w = QtWidgets.QWidget()
        f = QtWidgets.QFormLayout(w)
        self.an = {
            "standard_rmp_mv": dspin(-120.0, -20.0, a.standard_rmp_mv, 1.0, 1, " mV"),
            "reversal_mv": dspin(-40.0, 40.0, a.reversal_mv, 1.0, 1, " mV"),
            "nls_factor": dspin(0.0, 1.0, a.nls_factor, 0.05, 2),
            "mepp_rise_ms": dspin(0.05, 10.0, a.mepp_rise_ms, 0.1, 2, " ms"),
            "mepp_decay_ms": dspin(0.2, 50.0, a.mepp_decay_ms, 0.5, 2, " ms"),
            "mepp_threshold": dspin(2.0, 12.0, a.mepp_threshold, 0.5, 1),
            "mepp_min_amp_mv": dspin(0.0, 10.0, a.mepp_min_amp_mv, 0.05, 2, " mV"),
            "mepp_max_amp_mv": dspin(0.1, 50.0, a.mepp_max_amp_mv, 0.5, 2, " mV"),
            "lowpass_hz": dspin(100.0, 50000.0, a.lowpass_hz, 500.0, 0, " Hz"),
            "epp_blank_ms": dspin(0.0, 10.0, a.epp_blank_ms, 0.1, 2, " ms"),
            "epp_search_ms": dspin(1.0, 200.0, a.epp_search_ms, 1.0, 1, " ms"),
            "epp_baseline_ms": dspin(0.2, 50.0, a.epp_baseline_ms, 0.5, 1, " ms"),
            "r_min_step_na": dspin(0.01, 10.0, a.r_min_step_na, 0.01, 2, " nA"),
            "r_settle_ms": dspin(0.5, 500.0, a.r_settle_ms, 1.0, 1, " ms"),
            "r_average_ms": dspin(0.5, 200.0, a.r_average_ms, 1.0, 1, " ms"),
        }
        labels = {
            "standard_rmp_mv": "Standard resting potential (amplitudes are normalised to it)",
            "reversal_mv": "Endplate reversal potential",
            "nls_factor": "Non-linear summation factor f (McLachlan & Martin)",
            "mepp_rise_ms": "MEPP template rise time constant",
            "mepp_decay_ms": "MEPP template decay time constant",
            "mepp_threshold": "MEPP detection threshold",
            "mepp_min_amp_mv": "Smallest MEPP accepted",
            "mepp_max_amp_mv": "Largest MEPP accepted",
            "lowpass_hz": "Low-pass filter for measurements",
            "epp_blank_ms": "Stimulus artefact blanking",
            "epp_search_ms": "EPP peak search window after the stimulus",
            "epp_baseline_ms": "EPP baseline window before the stimulus",
            "r_min_step_na": "Resistance: smallest current step used",
            "r_settle_ms": "Resistance: wait after the step (several membrane time constants)",
            "r_average_ms": "Resistance: averaging window before and after the step",
        }
        for key, widget in self.an.items():
            f.addRow(labels[key], widget)
        return w

    def _ced_tab(self) -> QtWidgets.QWidget:
        c = self.rig.ced
        w = QtWidgets.QWidget()
        f = QtWidgets.QFormLayout(w)
        self.ed_dll = QtWidgets.QLineEdit(c.dll_path)
        self.ed_dll.setPlaceholderText("empty = search the usual places")
        self.ed_cmd = QtWidgets.QLineEdit(c.command_dir)
        self.ed_cmd.setPlaceholderText(r"empty = CED default (C:\1401)")
        self.cmb_clock = _combo(["H", "C", "T"], c.clock)
        self.cb_rising = QtWidgets.QCheckBox("External trigger on the rising edge (CED default is falling)")
        self.cb_rising.setChecked(c.ext_trigger_rising)
        self.sp_unit = QtWidgets.QSpinBox()
        self.sp_unit.setRange(0, 8)
        self.sp_unit.setValue(c.unit)
        f.addRow("Use1401 library (64-bit DLL)", self._with_browse(self.ed_dll, file=True))
        f.addRow("Command folder (ADCMEM, MEMDAC)", self._with_browse(self.ed_cmd, file=False))
        f.addRow("1401 number (0 = first found)", self.sp_unit)
        f.addRow("Clock source (H = 4 MHz, C = 1 MHz, T = 10 MHz)", self.cmb_clock)
        f.addRow(self.cb_rising)
        note = QtWidgets.QLabel(
            "The library and the standard command files come with CED's free '1401 Windows installer' "
            "(winsupp.exe from ced.co.uk); tick its option for programmers. Changes here take effect the next "
            "time you connect.")
        note.setWordWrap(True)
        f.addRow(note)
        return w

    def _with_browse(self, edit: QtWidgets.QLineEdit, file: bool) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        btn = QtWidgets.QToolButton(text="\u2026")

        def pick():
            if file:
                path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Use1401 library", edit.text(), "DLL (*.dll)")
            else:
                path = QtWidgets.QFileDialog.getExistingDirectory(self, "Command folder", edit.text())
            if path:
                edit.setText(path)

        btn.clicked.connect(pick)
        lay.addWidget(edit)
        lay.addWidget(btn)
        return w

    # ---- tables ----------------------------------------------------------
    def _fill_tables(self) -> None:
        self.tbl_ch.setRowCount(0)
        self.tbl_out.setRowCount(0)
        for c in self.rig.channels:
            self._add_channel(c)
        for o in self.rig.outputs:
            self._add_output(o)

    def _add_channel(self, c: ChannelConfig) -> None:
        r = self.tbl_ch.rowCount()
        self.tbl_ch.insertRow(r)
        self.tbl_ch.setItem(r, 0, _check_item(c.enabled))
        for col, value in ((1, c.name), (2, c.adc), (3, c.units), (4, f"{c.volts_per_unit:g}"), (6, f"{c.offset:g}")):
            self.tbl_ch.setItem(r, col, QtWidgets.QTableWidgetItem(str(value)))
        self.tbl_ch.setCellWidget(r, 5, _combo(["vm", "im", "aux"], c.role))

    def _add_output(self, o: OutputConfig) -> None:
        r = self.tbl_out.rowCount()
        self.tbl_out.insertRow(r)
        self.tbl_out.setItem(r, 0, _check_item(o.enabled))
        for col, value in ((1, o.name), (2, o.dac), (4, o.units), (5, f"{o.units_per_volt:g}"),
                           (6, f"{o.ttl_high_v:g}")):
            self.tbl_out.setItem(r, col, QtWidgets.QTableWidgetItem(str(value)))
        self.tbl_out.setCellWidget(r, 3, _combo(["ttl", "analog"], o.kind))

    def _defaults(self) -> None:
        d = default_rig()
        self.rig.channels, self.rig.outputs = d.channels, d.outputs
        self._fill_tables()

    # ---- reading the form back -------------------------------------------
    def _read(self) -> RigConfig:
        def text(table, r, c):
            item = table.item(r, c)
            return item.text().strip() if item else ""

        def on(table, r):
            return table.item(r, 0).checkState() == QtCore.Qt.CheckState.Checked

        channels = [ChannelConfig(name=text(self.tbl_ch, r, 1), adc=int(text(self.tbl_ch, r, 2)),
                                  units=text(self.tbl_ch, r, 3), volts_per_unit=float(text(self.tbl_ch, r, 4)),
                                  role=self.tbl_ch.cellWidget(r, 5).currentText(),
                                  offset=float(text(self.tbl_ch, r, 6) or 0), enabled=on(self.tbl_ch, r))
                    for r in range(self.tbl_ch.rowCount())]
        outputs = [OutputConfig(name=text(self.tbl_out, r, 1), dac=int(text(self.tbl_out, r, 2)),
                                kind=self.tbl_out.cellWidget(r, 3).currentText(), units=text(self.tbl_out, r, 4),
                                units_per_volt=float(text(self.tbl_out, r, 5) or 1),
                                ttl_high_v=float(text(self.tbl_out, r, 6) or 5), enabled=on(self.tbl_out, r))
                   for r in range(self.tbl_out.rowCount())]
        analysis = AnalysisConfig(**{k: w.value() for k, w in self.an.items()})
        ced = CEDConfig(dll_path=self.ed_dll.text().strip(), command_dir=self.ed_cmd.text().strip(),
                        unit=self.sp_unit.value(), clock=self.cmb_clock.currentText(),
                        ext_trigger_rising=self.cb_rising.isChecked())
        return RigConfig(device=self.rig.device, sample_rate_hz=self.sp_rate.value() * 1e3,
                         adc_range_v=self.rig.adc_range_v, dac_range_v=self.rig.dac_range_v,
                         dac_latency_s=self.sp_latency.value() * 1e-6, data_dir=self.rig.data_dir,
                         save_abf=self.rig.save_abf, channels=channels, outputs=outputs, analysis=analysis, ced=ced)

    def _accept(self) -> None:
        try:
            new = self._read()
        except ValueError:
            QtWidgets.QMessageBox.warning(self, "Rig settings", "A number in one of the tables could not be read.")
            return
        problems = new.validate()
        if new.analysis.mepp_decay_ms <= new.analysis.mepp_rise_ms:
            problems.append("The MEPP decay time constant must be longer than the rise time constant.")
        if problems:
            QtWidgets.QMessageBox.warning(self, "Rig settings", "\n".join(problems))
            return
        self._result = new
        self.accept()

    def result_config(self) -> RigConfig:
        return self._result

    # ---- calibration --------------------------------------------------------
    def _measure_latency(self) -> None:
        if self.device is None:
            QtWidgets.QMessageBox.information(self, "DAC-to-ADC delay", "Connect to the interface first.")
            return
        dac, ok = QtWidgets.QInputDialog.getInt(self, "DAC-to-ADC delay", "DAC output connected to the ADC:", 0, 0, 7)
        if not ok:
            return
        adc, ok = QtWidgets.QInputDialog.getInt(self, "DAC-to-ADC delay", "ADC input it is connected to:", 3, 0, 31)
        if not ok:
            return
        try:
            latency = measure_dac_latency(self.device, dac, adc, self.sp_rate.value() * 1e3)
        except DeviceError as exc:
            QtWidgets.QMessageBox.warning(self, "DAC-to-ADC delay", str(exc))
            return
        self.sp_latency.setValue(latency * 1e6)
        QtWidgets.QMessageBox.information(
            self, "DAC-to-ADC delay",
            f"Measured {latency * 1e6:.1f} \u00b5s at {self.sp_rate.value():g} kHz. It is used to correct every "
            "stimulus time. Measure again if you change the sample rate.")
