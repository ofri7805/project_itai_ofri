from pathlib import Path
import scipy.signal as signal
import numpy as np
import soundfile as sf

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / "output"
AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3"}

def save_stereo(
    left_channel: np.ndarray,
    right_channel: np.ndarray,
    sample_rate_hz: int,
    output_path: Path,
) -> None:
    """Write interleaved stereo WAV."""
    stereo = np.column_stack([left_channel, right_channel])
    max_val = np.max(np.abs(stereo))
    if max_val > 0:
        stereo = stereo / max_val
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, stereo, sample_rate_hz)
    
    
def process_song(
    left_channel: np.ndarray,
    right_channel: np.ndarray,
    sample_rate_hz: int,
    azimuth_deg: float,
    input_path: Path,
    output_dir: Path = OUTPUT_DIR
) -> Path:
    """Mono mix, pan, and save one stereo output file."""

    azimuth_label = int(azimuth_deg)
    output_name = f"{input_path.stem}_pan_{azimuth_label}deg.wav"
    output_path = output_dir / output_name
    save_stereo(left_channel, right_channel, sample_rate_hz, output_path)
    return output_path