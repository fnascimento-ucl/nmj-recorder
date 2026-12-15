@echo off
rem First-contact test of the CED 1401. Close Spike2, Signal and WinWCP first.
rem   check_1401.bat                    inputs only, nothing is sent to any output
rem   check_1401.bat --loopback 1 7     DAC 1 cabled to ADC 7: measures the DAC-to-ADC delay
rem   check_1401.bat --loopback 1 7 --save      ... and stores it in the rig settings
cd /d "%~dp0"
".venv\Scripts\python.exe" -m nmjrec.tools.ced_check %*
echo.
pause
