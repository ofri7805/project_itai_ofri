"""Load a song from input/, convert to mono, pan to stereo, save to output/."""

from pathlib import Path
import scipy.signal as signal
import numpy as np
import soundfile as sf

SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_DIR = SCRIPT_DIR / "input"
OUTPUT_DIR = SCRIPT_DIR / "output"
AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3"}


def mono_to_lr(mono_samples: np.ndarray, azimuth_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Pan mono samples to left/right using equal-power gains.

    Args:
        mono_samples: Mono signal (1D), float.
        azimuth_deg: 0 = full right, 90 = center, 180 = full left.

    Returns:
        (left_channel, right_channel) stereo pair with same length as mono_samples.
    """
    mono_samples = np.asarray(mono_samples, dtype=np.float64)
    azimuth_rad = np.deg2rad(np.clip(azimuth_deg, 0.0, 180.0))
    left_gain = np.sin(azimuth_rad / 2.0)   # 0° -> 0, 180° -> 1
    right_gain = np.cos(azimuth_rad / 2.0)  # 0° -> 1, 180° -> 0
    left_channel = left_gain * mono_samples
    right_channel = right_gain * mono_samples
    return left_channel, right_channel


def _audio_files_in(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        path for path in folder.iterdir()
        if path.is_file()
        and path.suffix.lower() in AUDIO_EXTENSIONS
        and path.parent.resolve() != OUTPUT_DIR.resolve()
    )

def resmple(audio_samples, current_sr, target_sr=44100):
    print(f"Original sampling rate is {current_sr} Hz. Resampling to 44100Hz...")
    num_new_samples = int(len(audio_samples) * (target_sr / current_sr))
    resampled_audio = signal.resample(audio_samples, num_new_samples)
    return resampled_audio, target_sr

def find_input_song() -> Path:
    """Return the first audio file in input/ or, if empty, in the project folder."""
    search_dirs = [INPUT_DIR, SCRIPT_DIR]
    for folder in search_dirs:
        audio_files = _audio_files_in(folder)
        if audio_files:
            return audio_files[0]
    raise FileNotFoundError(
        f"No audio file in {INPUT_DIR} or {SCRIPT_DIR}. "
        f"Supported: {', '.join(sorted(AUDIO_EXTENSIONS))}"
    )


def load_as_mono(audio_path: Path) -> tuple[np.ndarray, int]:
    """Load audio and return mono samples plus sample rate."""
    audio, sample_rate_hz = sf.read(audio_path, always_2d=True, dtype="float64")
    if audio.shape[1] == 1:
        mono_samples = audio[:, 0]
    else:
        mono_samples = audio.mean(axis=1)
    if (sample_rate_hz != 44100):
        mono_samples, sample_rate_hz = resmple(mono_samples,sample_rate_hz,44100)
    return mono_samples, int(sample_rate_hz)


def save_stereo(
    left_channel: np.ndarray,
    right_channel: np.ndarray,
    sample_rate_hz: int,
    output_path: Path,
) -> None:
    """Write interleaved stereo WAV."""
    stereo = np.column_stack([left_channel, right_channel]).astype(np.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, stereo, sample_rate_hz)


def process_song(
    input_path: Path,
    output_dir: Path,
    azimuth_deg: float,
) -> Path:
    """Mono mix, pan, and save one stereo output file."""
    mono_samples, sample_rate_hz = load_as_mono(input_path)
    left_channel, right_channel = mono_to_lr(mono_samples, azimuth_deg)

    azimuth_label = int(azimuth_deg)
    output_name = f"{input_path.stem}_pan_{azimuth_label}deg.wav"
    output_path = output_dir / output_name
    save_stereo(left_channel, right_channel, sample_rate_hz, output_path)
    return output_path


# def main() -> None:
    # INPUT_DIR.mkdir(exist_ok=True)
    # OUTPUT_DIR.mkdir(exist_ok=True)

    # input_path = find_input_song()
    # azimuth_full_right = 0.0
    # azimuth_full_left = 180.0

    # out_right = process_song(input_path, OUTPUT_DIR, azimuth_full_right)
    # out_left = process_song(input_path, OUTPUT_DIR, azimuth_full_left)

    # print(f"Input:  {input_path}")
    # print(f"Output: {out_right}")
    # print(f"Output: {out_left}")


# if __name__ == "__main__":
#     main()
