import math
import sys
from pathlib import Path
import scipy.signal as signal
import numpy as np
import soundfile as sf

SCRIPT_DIR = (
    Path(sys.executable).resolve().parent
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parent
)
INPUT_DIR = SCRIPT_DIR / "input"
OUTPUT_DIR = SCRIPT_DIR / "output"
AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3"}

# ==========================================
# Input Functions (Import)
# ==========================================

def _audio_files_in(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        path for path in folder.iterdir()
        if path.is_file()
        and path.suffix.lower() in AUDIO_EXTENSIONS
        and path.parent.resolve() != OUTPUT_DIR.resolve()
    )

def resample(audio_samples, current_sr, target_sr=44100):
    current_sr = int(round(current_sr))
    target_sr = int(round(target_sr))
    if current_sr == target_sr or len(audio_samples) == 0:
        return np.asarray(audio_samples, dtype=np.float64), target_sr
    g = math.gcd(current_sr, target_sr)
    up, down = target_sr // g, current_sr // g
    # Polyphase rational resampling is ~100x faster than giant-FFT resample and avoids prime-length stalls
    if max(up, down) <= 1000:
        resampled_audio = signal.resample_poly(audio_samples, up, down)
    else:
        num_new_samples = int(round(len(audio_samples) * (target_sr / current_sr)))
        resampled_audio = signal.resample(audio_samples, num_new_samples)
    return np.asarray(resampled_audio, dtype=np.float64), target_sr

def find_input_song(n) -> Path:
    """Return the num audio file in input/ or, if empty, in the project folder."""
    search_dirs = [INPUT_DIR, SCRIPT_DIR]
    for folder in search_dirs:
        audio_files = _audio_files_in(folder)
        if audio_files:
            return audio_files[n]
    raise FileNotFoundError(
        f"No audio file in {INPUT_DIR} or {SCRIPT_DIR}. "
        f"Supported: {', '.join(sorted(AUDIO_EXTENSIONS))}"
    )

def load_as_mono(audio_path: Path, target_sr: int | None = 44100) -> tuple[np.ndarray, int]:
    """Load audio and return mono samples plus sample rate."""
    audio, sample_rate_hz = sf.read(audio_path, always_2d=True, dtype="float64")
    if audio.shape[1] == 1:
        mono_samples = audio[:, 0]
    else:
        mono_samples = audio.mean(axis=1)
    if target_sr is not None and int(sample_rate_hz) != int(target_sr):
        mono_samples, sample_rate_hz = resample(mono_samples, sample_rate_hz, target_sr)
    return mono_samples, int(sample_rate_hz)

# ==========================================
# Output Functions (Export)
# ==========================================

def save_stereo(
    left_channel: np.ndarray,
    right_channel: np.ndarray,
    sample_rate_hz: int,
    output_path: Path,
) -> None:
    """Write interleaved stereo WAV and prevent clipping."""
    stereo = np.column_stack([left_channel, right_channel])
    max_val = np.max(np.abs(stereo))
    if max_val > 0:
        stereo = stereo / max_val
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, stereo, sample_rate_hz)

def export_recorded_session(recorded_L, recorded_R, sample_rate_hz, input_path):
    """Takes the recorded blocks from the real-time session and exports to WAV."""
    print("Exporting real-time session to WAV...")
    final_L = np.concatenate(recorded_L)
    final_R = np.concatenate(recorded_R)
    
    output_name = f"{Path(input_path).stem}_realtime_session.wav"
    output_path = OUTPUT_DIR / output_name
    
    save_stereo(final_L, final_R, sample_rate_hz, output_path)
    print(f"Saved session successfully to {output_path}")