#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v python3 >/dev/null 2>&1; then
    echo "Error: python3 not found. Please install Python 3.10+."
    exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
    echo "[1/2] Creating virtual environment (.venv)..."
    python3 -m venv .venv
fi

if ! .venv/bin/python -c "import PyQt6, numpy, scipy, h5py, sounddevice, soundfile" >/dev/null 2>&1; then
    echo "[2/2] Installing dependencies from requirements.txt..."
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/python -m pip install -r requirements.txt
fi

echo "Launching 3D Spatial Audio Interface (use stereo headphones)..."
exec .venv/bin/python spatial_gui.py
