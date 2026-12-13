@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo   Spatial Audio Demonstration System (SIPL - Technion ECE)
echo ============================================================
echo.

set "PY_CMD="
where py >nul 2>&1
if %errorlevel%==0 (
    set "PY_CMD=py -3"
) else (
    where python >nul 2>&1
    if %errorlevel%==0 (
        set "PY_CMD=python"
    )
)

if "%PY_CMD%"=="" (
    echo [ERROR] Python 3 was not found on this computer.
    echo.
    echo For zero-install usage on Windows, use the Portable Release ZIP
    echo ^(double-click SpatialAudioDemo.exe^) instead, or install Python 3.10+
    echo from https://www.python.org/downloads/
    echo.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/2] Creating isolated Python virtual environment ^(.venv^)...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
)

".venv\Scripts\python.exe" -c "import PyQt6, numpy, scipy, h5py, sounddevice, soundfile" >nul 2>&1
if errorlevel 1 (
    echo [2/2] Installing dependencies from requirements.txt ^(first run only^)...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Dependency installation failed. Check internet connection.
        pause
        exit /b 1
    )
)

echo Launching 3D Spatial Audio Interface...
echo ^(Plug in stereo headphones for the binaural effect.^)
echo.
".venv\Scripts\pythonw.exe" spatial_gui.py
if errorlevel 1 (
    ".venv\Scripts\python.exe" spatial_gui.py
    pause
)
endlocal
