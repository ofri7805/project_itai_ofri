@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo   Spatial Audio Demonstration System (SIPL - Technion ECE)
echo ============================================================
echo.

rem Use the first Python that really runs (the Microsoft Store placeholder does not)
set "PY_CMD="
call :try ".venv\Scripts\python.exe"
call :try py -3
call :try python
call :try "%USERPROFILE%\anaconda3\python.exe"
call :try "%USERPROFILE%\miniconda3\python.exe"
call :try "%LOCALAPPDATA%\anaconda3\python.exe"
call :try "%LOCALAPPDATA%\miniconda3\python.exe"
call :try "%ProgramData%\anaconda3\python.exe"
call :try "%ProgramData%\miniconda3\python.exe"

if not defined PY_CMD (
    echo [ERROR] Python 3.10 or newer was not found on this computer.
    echo.
    echo For zero-install usage on Windows, use the Portable Release ZIP
    echo ^(double-click SpatialAudioDemo.exe^) instead, or install Python
    echo from https://www.python.org/downloads/
    echo.
    pause
    exit /b 1
)

%PY_CMD% run_spatial_audio.py
if errorlevel 1 (
    echo.
    pause
    exit /b 1
)
exit /b 0

:try
if defined PY_CMD exit /b 0
%* -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1
if not errorlevel 1 set "PY_CMD=%*"
exit /b 0
