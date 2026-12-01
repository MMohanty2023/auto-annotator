@echo off
setlocal
cd /d "%~dp0"

rem Prefer the existing project environment (..\.venv) that already has torch + ultralytics installed.
if exist "..\.venv\Scripts\python.exe" (
    set "PY=..\.venv\Scripts\python.exe"
    goto run
)

where py >nul 2>nul
if errorlevel 1 (
    echo Python launcher was not found. Install Python 3.11+ and try again.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating local virtual environment...
    py -m venv .venv
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install --upgrade pip
"%PY%" -m pip install -r requirements.txt

:run
"%PY%" -m streamlit run app.py --server.address localhost --browser.gatherUsageStats false
endlocal
