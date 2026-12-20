"""
Starts the 3D interface (spatial_gui.py) from its own Python environment (.venv).

Run it with any Python 3.10+: open it in Spyder and press F5, or let Run_Spatial_Audio.bat call it.
The first run creates .venv and installs requirements.txt. The interface is a separate process,
so it does not clash with the packages (or the Qt version) that Spyder / Anaconda already loaded.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
WINDOWS = os.name == "nt"
VENV_PYTHON = VENV / ("Scripts/python.exe" if WINDOWS else "bin/python")
VENV_PYTHONW = VENV / "Scripts/pythonw.exe" if WINDOWS else VENV_PYTHON
LOG_FILE = VENV / "last_run.log"
CHECK = "import PyQt6.QtWidgets, numpy, scipy, h5py, sounddevice, soundfile, matplotlib"

# Anaconda ships its own icuuc.dll, which PyQt6 cannot use. Load the one of Windows first.
ICU_FIX = ('import ctypes, os; p = os.path.join(os.environ.get("SystemRoot", r"C:\\Windows"), "System32", "icuuc.dll"); '
           'os.path.isfile(p) and ctypes.WinDLL(p)\n')


def clean_env():
    """The environment without settings of Spyder / Anaconda that would leak into .venv."""
    drop = {"PYTHONPATH", "PYTHONHOME", "QT_API", "QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH", "MPLBACKEND"}
    return {k: v for k, v in os.environ.items() if k.upper() not in drop}


def run(*args):
    """Run a command and show its output, also in the Spyder console. Returns True on success."""
    flags = subprocess.CREATE_NO_WINDOW if WINDOWS else 0
    with subprocess.Popen([str(a) for a in args], cwd=ROOT, env=clean_env(), creationflags=flags,
                          stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace") as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
    return proc.returncode == 0


def dependencies_ok():
    flags = subprocess.CREATE_NO_WINDOW if WINDOWS else 0
    return subprocess.run([str(VENV_PYTHON), "-c", CHECK], cwd=ROOT, env=clean_env(), creationflags=flags,
                          stdin=subprocess.DEVNULL, capture_output=True).returncode == 0


def prepare():
    if not VENV_PYTHON.is_file():
        print("[1/2] Creating the Python environment (.venv)...", flush=True)
        if not run(sys.executable, "-m", "venv", VENV):
            raise RuntimeError("Could not create .venv")
    if WINDOWS:
        (VENV / "Lib/site-packages/use_windows_icu.pth").write_text(ICU_FIX, encoding="ascii")
    if not dependencies_ok():
        print("[2/2] Installing requirements.txt (first run only, takes a few minutes)...", flush=True)
        if not run(VENV_PYTHON, "-m", "pip", "install", "--disable-pip-version-check", "-r", "requirements.txt"):
            raise RuntimeError("Installing the dependencies failed (see the message above; check the internet connection).")
        if not dependencies_ok():
            run(VENV_PYTHON, "-c", CHECK)
            raise RuntimeError("The dependencies were installed but cannot be loaded (see above).")


def launch():
    print("Opening the 3D Spatial Audio interface... (plug in stereo headphones)", flush=True)
    with open(LOG_FILE, "w", encoding="utf-8") as log:
        proc = subprocess.Popen([str(VENV_PYTHONW), str(ROOT / "spatial_gui.py")], cwd=ROOT, env=clean_env(),
                                stdin=subprocess.DEVNULL, stdout=log, stderr=log)
    for _ in range(8):  # a crash at startup shows up within a few seconds
        time.sleep(0.5)
        if proc.poll() not in (None, 0):
            raise RuntimeError("The interface stopped:\n" + LOG_FILE.read_text(encoding="utf-8", errors="replace"))


def main():
    if sys.version_info < (3, 10):
        raise RuntimeError("Python 3.10 or newer is required")
    prepare()
    launch()


if __name__ == "__main__":
    main()
