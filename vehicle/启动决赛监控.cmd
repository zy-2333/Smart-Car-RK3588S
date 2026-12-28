@echo off
setlocal
cd /d "%~dp0Final-Local" || exit /b 1
".venv\Scripts\python.exe" -I -B "start_monitor.py" %*
if errorlevel 1 pause
