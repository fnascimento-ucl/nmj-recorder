@echo off
rem Starts the NMJ Recorder. Double-click this file, or make a desktop shortcut to it.
rem Add --sim to start on the simulated rig:  run_nmj_recorder.bat --sim
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
    echo The Python environment (.venv) is missing. See README.md, "Installing on another PC".
    pause
    exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" -m nmjrec %*
