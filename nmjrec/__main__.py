"""Start the NMJ Recorder:  python -m nmjrec [--sim] [--config rig_config.json] [recording.h5]"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _report_crashes(log_path: Path) -> None:
    """Show unexpected errors in a dialog and keep them in a log: the program normally runs without a console."""
    import time
    import traceback

    from PySide6 import QtWidgets

    def hook(kind, value, tb):
        text = "".join(traceback.format_exception(kind, value, tb))
        try:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"\n--- {time.strftime('%Y-%m-%d %H:%M:%S')} ---\n{text}")
        except OSError:
            pass
        sys.__excepthook__(kind, value, tb)
        box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Icon.Critical, "NMJ Recorder: unexpected error",
                                    f"{kind.__name__}: {value}\n\nA recording in progress keeps running and its file "
                                    f"stays valid. Details were added to {log_path}.")
        box.setDetailedText(text)
        box.exec()

    sys.excepthook = hook


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nmjrec", description="NMJ Recorder: MEPP and EPP acquisition and analysis")
    parser.add_argument("recording", nargs="?", help="open this recording in the review window")
    parser.add_argument("--sim", action="store_true", help="start on the simulated rig, whatever the settings say")
    parser.add_argument("--config", default=None, help="rig settings file (default: rig_config.json in the project)")
    args = parser.parse_args(argv)

    from PySide6 import QtWidgets

    from .config import DEFAULT_CONFIG_PATH, RigConfig
    from .gui import theme
    from .gui.main_window import MainWindow

    config_path = Path(args.config) if args.config else DEFAULT_CONFIG_PATH
    rig = RigConfig.load(config_path)
    saved_device = rig.device
    if args.sim:
        rig.device = "sim"
    if sys.platform == "win32":  # its own taskbar button and icon, not Python's
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("ucl.nmjrec.recorder")
    app = QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName("NMJ Recorder")
    icon = Path(__file__).with_name("gui") / "nmj.ico"
    if icon.exists():
        from PySide6 import QtGui

        app.setWindowIcon(QtGui.QIcon(str(icon)))
    _report_crashes(config_path.with_name("nmjrec_error.log"))
    pal = theme.apply(app)
    window = MainWindow(rig, config_path, pal, saved_device=saved_device)
    window.showMaximized()
    if args.recording:
        window.open_review(args.recording)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
