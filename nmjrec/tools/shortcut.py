"""Desktop shortcut with the program's own icon: "NMJ" in magenta.

    python -m nmjrec.tools.shortcut            make or refresh the desktop shortcut
    python -m nmjrec.tools.shortcut --icon     only redraw nmjrec/gui/nmj.ico

The icon file is part of the program (the window and the taskbar use it too);
it is drawn here rather than by hand so that it can be changed in one place.
"""
from __future__ import annotations

import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ICON_PATH = ROOT / "nmjrec" / "gui" / "nmj.ico"
MAGENTA = "#EC008C"
SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)


def _draw(size: int) -> bytes:
    """One square PNG: bold magenta NMJ, as large as fits, on a white rounded tile."""
    from PySide6 import QtCore, QtGui

    img = QtGui.QImage(size, size, QtGui.QImage.Format.Format_ARGB32)
    img.fill(QtCore.Qt.GlobalColor.transparent)
    p = QtGui.QPainter(img)
    p.setRenderHints(QtGui.QPainter.RenderHint.Antialiasing | QtGui.QPainter.RenderHint.TextAntialiasing)
    edge = max(1.0, size / 32)
    tile = QtCore.QRectF(edge / 2, edge / 2, size - edge, size - edge)
    p.setPen(QtGui.QPen(QtGui.QColor(MAGENTA), edge))
    p.setBrush(QtGui.QColor("white"))
    p.drawRoundedRect(tile, size * 0.18, size * 0.18)
    font = QtGui.QFont("Arial")
    font.setBold(True)
    font.setPixelSize(100)
    path = QtGui.QPainterPath()
    path.addText(0, 0, font, "NMJ")  # as an outline, so it can be scaled to fill the tile exactly
    box = path.boundingRect()
    room = size - 2 * edge - 2 * max(1.0, size * 0.07)
    k = room / box.width()
    p.translate(size / 2, size / 2)
    p.scale(k, k)
    p.translate(-box.center())
    p.fillPath(path, QtGui.QColor(MAGENTA))
    p.end()
    data = QtCore.QByteArray()
    buf = QtCore.QBuffer(data)
    buf.open(QtCore.QIODevice.OpenModeFlag.WriteOnly)
    img.save(buf, "PNG")
    return bytes(data)


def build_icon(path: Path = ICON_PATH) -> Path:
    """Write the .ico with every size Windows asks for (PNG entries)."""
    from PySide6 import QtGui

    app = QtGui.QGuiApplication.instance() or QtGui.QGuiApplication(sys.argv[:1])  # fonts need one
    pngs = [(s, _draw(s)) for s in SIZES]
    out = bytearray(struct.pack("<HHH", 0, 1, len(pngs)))
    offset = 6 + 16 * len(pngs)
    for s, png in pngs:
        out += struct.pack("<BBBBHHII", s % 256, s % 256, 0, 0, 1, 32, len(png), offset)
        offset += len(png)
    for _, png in pngs:
        out += png
    path.write_bytes(bytes(out))
    del app
    return path


def make_shortcut(name: str = "NMJ Recorder") -> Path:
    """Create or replace the desktop shortcut to run_nmj_recorder.bat, with the icon."""
    if sys.platform != "win32":
        raise OSError("Desktop shortcuts are made on Windows only.")
    if not ICON_PATH.exists():
        build_icon()
    script = (
        "$d = [Environment]::GetFolderPath('Desktop'); "
        "$s = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $d ($env:NMJ_NAME + '.lnk'))); "
        "$s.TargetPath = $env:NMJ_TARGET; $s.WorkingDirectory = $env:NMJ_DIR; "
        "$s.IconLocation = $env:NMJ_ICON + ',0'; $s.WindowStyle = 7; "
        "$s.Description = 'NMJ Recorder: MEPP and EPP acquisition'; $s.Save(); $s.FullName"
    )
    import os

    env = dict(os.environ, NMJ_NAME=name, NMJ_TARGET=str(ROOT / "run_nmj_recorder.bat"), NMJ_DIR=str(ROOT),
               NMJ_ICON=str(ICON_PATH))
    done = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script], env=env,
                          capture_output=True, text=True, check=True)
    return Path(done.stdout.strip().splitlines()[-1])


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if "--icon" in args:
        print(build_icon())
        return 0
    print(make_shortcut())
    return 0


if __name__ == "__main__":
    sys.exit(main())
