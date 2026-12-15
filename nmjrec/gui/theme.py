"""Colours and plot styling, in a light and a dark variant.

The window itself is pink: backgrounds, buttons, headers and highlights come
from the ``chrome`` colours below. The plots keep a neutral surface and the
channel colours, because those were chosen to stay distinguishable from each
other (including for colour-blind readers) and a tinted surface would cost
contrast exactly where the data are read.

Channel colours are assigned by the channel's position in the rig settings and
never change with what is enabled, so "Vm is blue" stays true everywhere.
Status colours (recording, error) are separate from the channel colours and
always appear together with a text label.
"""
from __future__ import annotations

import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

LIGHT = dict(
    surface="#ffffff", text="#191919", text2="#666666",
    series=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
    faint="#b6d5f8", good="#0aac23", critical="#dc3c3d",
    # the pink window around the plots; text colours here are checked for contrast against it
    chrome=dict(window="#fde7f0", base="#ffffff", alt_base="#fff3f8", button="#f8c9db", toolbar="#f9d3e2",
                border="#eda6c2", accent="#d6336c", accent_text="#ffffff", title="#a61e4d", text2="#5f5560",
                disabled="#a8899a", critical="#c4202a"),
)
DARK = dict(
    surface="#191919", text="#efefef", text2="#9c9c9c",
    series=["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
    faint="#1757ac", good="#0aac23", critical="#eb6263",
    chrome=dict(window="#2b1721", base="#1d1017", alt_base="#25141c", button="#4c2338", toolbar="#351b28",
                border="#6b3350", accent="#f783ac", accent_text="#191919", title="#faa2c1", text2="#b9a3ad",
                disabled="#8a6f7c", critical="#eb6263"),
)


def apply(app: QtWidgets.QApplication) -> dict:
    """Choose the palette that matches the system theme, paint the application pink and configure pyqtgraph."""
    dark = app.styleHints().colorScheme() == QtCore.Qt.ColorScheme.Dark
    pal = DARK if dark else LIGHT
    pg.setConfigOptions(background=pal["surface"], foreground=pal["text2"], antialias=False)
    app.setStyle("Fusion")  # the native Windows style ignores most palette colours
    app.setPalette(_qt_palette(pal))
    app.setStyleSheet(_style_sheet(pal))
    return pal


def _qt_palette(pal: dict) -> QtGui.QPalette:
    c, Role, Group = pal["chrome"], QtGui.QPalette.ColorRole, QtGui.QPalette.ColorGroup
    q = QtGui.QPalette()
    for role, colour in [
        (Role.Window, c["window"]), (Role.WindowText, pal["text"]), (Role.Base, c["base"]),
        (Role.AlternateBase, c["alt_base"]), (Role.Text, pal["text"]), (Role.Button, c["button"]),
        (Role.ButtonText, pal["text"]), (Role.BrightText, c["accent_text"]), (Role.Highlight, c["accent"]),
        (Role.HighlightedText, c["accent_text"]), (Role.Link, c["title"]), (Role.ToolTipBase, c["alt_base"]),
        (Role.ToolTipText, pal["text"]), (Role.PlaceholderText, c["disabled"]),
    ]:
        q.setColor(role, QtGui.QColor(colour))
    for role in (Role.WindowText, Role.Text, Role.ButtonText):
        q.setColor(Group.Disabled, role, QtGui.QColor(c["disabled"]))
    return q


def _style_sheet(pal: dict) -> str:
    c = pal["chrome"]
    return f"""
        QToolBar {{ background: {c['toolbar']}; border: none; border-bottom: 1px solid {c['border']};
                    spacing: 2px; padding: 3px; }}
        QToolBar QToolButton {{ padding: 4px 9px; border-radius: 5px; color: {pal['text']}; }}
        QToolBar QToolButton:hover {{ background: {c['button']}; }}
        QToolBar QToolButton:pressed {{ background: {c['border']}; }}
        QToolBar QToolButton:disabled {{ color: {c['disabled']}; }}
        QStatusBar {{ background: {c['window']}; border-top: 1px solid {c['border']}; }}
        QGroupBox {{ border: 1px solid {c['border']}; border-radius: 6px; margin-top: 11px; padding-top: 5px; }}
        QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; color: {c['title']};
                            font-weight: 600; }}
        QPlainTextEdit, QTableWidget {{ border: 1px solid {c['border']}; border-radius: 4px; }}
        QSplitter::handle {{ background: {c['window']}; }}
        QToolTip {{ background: {c['alt_base']}; color: {pal['text']}; border: 1px solid {c['border']}; }}
    """


def series_color(pal: dict, index: int) -> str:
    return pal["series"][index % len(pal["series"])]


def faint_color(pal: dict, index: int, amount: float = 0.68) -> str:
    """The channel's colour pushed most of the way to the surface: earlier sweeps behind the newest one."""
    a = QtGui.QColor(series_color(pal, index))
    b = QtGui.QColor(pal["surface"])
    mix = [round(x + (y - x) * amount) for x, y in ((a.red(), b.red()), (a.green(), b.green()), (a.blue(), b.blue()))]
    return QtGui.QColor(*mix).name()


class Axis(pg.AxisItem):
    """Axis that can be restricted to whole numbers (sweep number, stimulus number)."""

    integers = False

    def tickValues(self, minVal, maxVal, size):
        levels = super().tickValues(minVal, maxVal, size)
        if not self.integers:
            return levels
        seen: set[int] = set()
        out = []
        for spacing, values in levels:
            keep = []
            for v in values:
                if abs(v - round(v)) < 1e-6 and round(v) not in seen:
                    seen.add(round(v))
                    keep.append(float(round(v)))
            if keep:
                out.append((max(spacing, 1.0), keep))
        return out

    def tickStrings(self, values, scale, spacing):
        if self.integers:
            return [f"{round(v * scale):d}" for v in values]
        return super().tickStrings(values, scale, spacing)

    def updateAutoSIPrefix(self):
        # pyqtgraph rescales the numbers once more at the moment automatic SI prefixes are switched off
        # (seconds would be drawn as milliseconds under a label that says "s"). Off means no scaling.
        if self.autoSIPrefix:
            super().updateAutoSIPrefix()
        else:
            self.autoSIPrefixScale = 1.0
            self.labelUnitPrefix = ""
            self._updateLabel()


def axes() -> dict:
    """Axis items for a new plot: pass as ``axisItems=theme.axes()``."""
    return {"bottom": Axis("bottom"), "left": Axis("left")}


def integer_x(plot: pg.PlotItem, on: bool = True, name: str = "bottom") -> None:
    axis = plot.getAxis(name)
    if isinstance(axis, Axis) and axis.integers != on:
        axis.integers = on
        axis.picture = None
        axis.update()


def style_plot(plot: pg.PlotItem, pal: dict, left: str = "", bottom: str = "") -> None:
    plot.showGrid(x=True, y=True, alpha=0.12)
    for name, text in (("left", left), ("bottom", bottom)):
        axis = plot.getAxis(name)
        axis.enableAutoSIPrefix(False)
        axis.autoSIPrefixScale = 1.0  # numbers are always in the units the label states
        axis.setPen(pg.mkPen(pal["text2"], width=1))
        axis.setTextPen(pg.mkPen(pal["text2"]))
        if text:
            axis.setLabel(text, color=pal["text"])
    plot.getAxis("left").setWidth(62)  # stacked plots share the same left edge


def big_font(points: float = 15.0) -> QtGui.QFont:
    font = QtGui.QFont()
    font.setPointSizeF(points)
    font.setWeight(QtGui.QFont.Weight.DemiBold)
    return font


def dspin(lo: float, hi: float, value: float, step: float = 1.0, decimals: int = 1,
          suffix: str = "") -> QtWidgets.QDoubleSpinBox:
    w = QtWidgets.QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(decimals)
    w.setSingleStep(step)
    w.setValue(value)
    w.setSuffix(suffix)
    w.setKeyboardTracking(False)
    return w


def ispin(lo: int, hi: int, value: int, suffix: str = "") -> QtWidgets.QSpinBox:
    w = QtWidgets.QSpinBox()
    w.setRange(lo, hi)
    w.setValue(value)
    w.setSuffix(suffix)
    w.setKeyboardTracking(False)
    return w
