# Spatial Audio Demonstration System

Real-time 3D binaural spatial audio rendering system for stereo headphones, developed at **SIPL (Signal & Image Processing Lab)**, Viterbi Faculty of Electrical & Computer Engineering, Technion.

- **Authors:** Itai Barzilai & Ofri Zahavi
- **Supervisor:** Hadas Ofir
- **Project:** Project A (`P 10799-2-26`, Spring 2026)

---

## Quick Start for Lab Staff (Zero Installation — Windows)

> **Important:** Wear **stereo headphones** — binaural HRTF rendering requires full Left/Right acoustic isolation.

1. Download **`SpatialAudioDemo_Windows_Portable.zip`** from the [GitHub Releases](../../releases) page (or from the lab handoff folder).
2. Right-click the ZIP → **Extract All…** to any local folder (e.g., Desktop).
3. Open the extracted `SpatialAudioDemo` folder and double-click **`SpatialAudioDemo.exe`**.
   - *(If Windows SmartScreen shows a blue prompt for an unsigned university app, click **More info → Run anyway**.)*
4. Click **Play** (or switch to the **Audio** tab to pick a demo track, synthesized **Helicopter / Mosquito** scene, or test signal) and drag the sound source around the 3D sphere.

You can drop any `.mp3`, `.wav`, `.flac`, or `.ogg` file into the `input/` folder next to `SpatialAudioDemo.exe` (or open it from the **Audio** tab). Recorded sessions, offline trajectory renders, and blind-test CSV exports are saved to `output/`.

---

## Quick Start from Source (Windows / macOS / Linux)

Requires **Python 3.10–3.14**.

- **Windows:** Double-click **`Run_Spatial_Audio.bat`** (automatically creates `.venv`, installs dependencies on first run, and launches the GUI).
- **Spyder / Anaconda:** Open **`run_spatial_audio.py`** and press **F5**. It uses the same `.venv` and opens the GUI in its own process, so it does not clash with the packages Spyder uses.
- **macOS / Linux:**
  ```bash
  chmod +x run_spatial_audio.sh
  ./run_spatial_audio.sh
  ```
- **Manual CLI:**
  ```bash
  pip install -r requirements.txt
  python spatial_gui.py
  ```

---

## Features & Interface Overview

| Tab | Capabilities |
|---|---|
| **Position** | Interactive 3D sphere (`SphereView`) + synced Top (orthographic azimuth with `±30°`/`±60°` elevation rings) & Side (elevation) dials, 5 animated camera views (keys `1`–`5`), live triangle & barycentric weight visualization |
| **Path** | Smooth spherical trajectories (`Circle`, `Vertical bounce`, `Spiral`, `Left↔Right`, `Front↔Back`), 30 Hz mouse gesture recording, keyframe editor, JSON save/load, background offline WAV render |
| **Game** | Blind localization test (Metric 3): 5 hidden rounds across 3 difficulty tiers, non-linear accuracy score, automatic Front–Back confusion tagging, hidden left/right level meters, CSV export |
| **Audio** | Built-in demo music & speech tracks (`input/`, including `French Numbers (Speech).mp3`), synthesized **Helicopter** & **Mosquito** scenes (Doppler + air absorption + distance gain), broadband test signals (Pink Noise, Noise Bursts, softened Click Train), custom `.sofa` loader, live WAV recording |
| **Settings** | Live A/B interpolation switcher (`Log-Mag + ITD`, `Barycentric`, `Nearest`), Anti-Click Raised-Cosine Crossfade toggle (with built-in A/B listening recipe), low-latency Windows WASAPI output selector, angular speed limiter |

### Keyboard Shortcuts
- **Left-drag** on 3D sphere / 2D dials: move sound source in real time
- **Right-drag / Mouse wheel** on 3D sphere: orbit camera & zoom
- **Arrow keys (`Shift` for fine 1° steps):** nudge azimuth / elevation
- **`Space` / `Home`:** play–pause / reset source to front `(0°, 0°)`
- **`1`–`5`:** switch camera preset (`3D`, `Front`, `Top`, `Side`, `Behind`)
- **`Enter`:** submit guess / advance round in the blind localization game

---

## Architecture & Verification

- **Head-Related Transfer Function (HRTF) Dataset:** SADIE II Subject D2 (`D2_44K_16bit_256tap_FIR_SOFA.sofa` — 8,802 directions, 256-tap FIR filters at 44.1 kHz), triangulated into 17,600 spherical triangles with pre-computed inverse basis matrices (`spatial_parser.py`).
- **Spatial Audio Engine (`dsp_engine.py`):** Coherence-weighted Log-Magnitude + Minimum-Phase + per-ear arrival-delay (ITD) interpolation, Overlap-Save FFT filtering (`L = 512`, `N = 1024`), and 512-sample Raised-Cosine Crossfade (`−55.2 dB` click suppression).
- **Real-Time Multi-Process Audio (`audio_process.py`, `audio_engine.py`):** Dedicated child audio process (keeps 3D graphics from stalling playback), lock-free 28-value shared memory bridge (`0.48 µs`), low-latency Windows WASAPI output (`31.1 ms` mean end-to-end latency, `1.82 ms` mean block time, 0 dropouts).
- **Leave-One-Out Evaluation:** Run `python evaluate_interpolation.py` to reproduce the 4-fold random & whole-ring cross-validation table and `output/hrtf_interpolation_eval.png`.

---

## Rebuilding the Windows Portable Bundle

```bash
python packaging/build_windows_portable.py
```
Generates `packaging/dist/SpatialAudioDemo/` and `packaging/dist/SpatialAudioDemo_Windows_Portable.zip`.
