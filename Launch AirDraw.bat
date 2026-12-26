@echo off
cd /d "%~dp0"
if not exist "venv\Scripts\pythonw.exe" (
    echo AirDraw's virtual environment was not found. See README.md for setup.
    pause
    exit /b 1
)
start "" "venv\Scripts\pythonw.exe" "launch_studio.pyw"
