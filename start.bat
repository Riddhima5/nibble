@echo off
REM Double-click to start Nibble (API + website). Close this window or press Ctrl+C to stop.
cd /d "%~dp0"
python run.py %*
pause
