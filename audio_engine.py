"""
Real-time playback engine shared by the GUI and the sound card.

The GUI thread only changes the state (target direction, gain, play/pause...),
and the sounddevice callback reads it once per block under a lock.
"""
import threading
import time

import numpy as np

from dsp_engine import Spatializer, direction_vector, vector_to_angles
from import_export_audio import save_stereo

TEST_SIGNALS = ("Pink noise", "Noise bursts", "Click train")


def make_test_signal(kind, sample_rate, seconds=10.0):
    """Synthetic mono signals that are easy to localize (broadband, transient)."""
    n = int(sample_rate * seconds)
    rng = np.random.default_rng(0)
    white = rng.standard_normal(n)

    # Pink noise: shape white noise with 1/sqrt(f) in the frequency domain
    spectrum = np.fft.rfft(white)
    f = np.arange(len(spectrum))
    f[0] = 1
    pink = np.fft.irfft(spectrum / np.sqrt(f), n=n)
    pink /= np.max(np.abs(pink))

    if kind == "Pink noise":
        return 0.5 * pink
    if kind == "Noise bursts":
        # 250 ms on / 250 ms off, with 5 ms ramps to avoid clicks
        period, on = int(0.5 * sample_rate), int(0.25 * sample_rate)
        ramp = int(0.005 * sample_rate)
        gate_one = np.zeros(period)
        gate_one[:on] = 1.0
        gate_one[:ramp] = np.linspace(0, 1, ramp)
        gate_one[on - ramp:on] = np.linspace(1, 0, ramp)
        gate = np.tile(gate_one, n // period + 1)[:n]
        return 0.5 * pink * gate
    if kind == "Click train":
        # 4 gentle Hann-windowed broadband clicks per second (comfortable in headphones)
        signal = np.zeros(n)
        click_len = int(0.0025 * sample_rate)
        click = white[:click_len] * np.hanning(click_len)
        click = 0.35 * click / max(np.max(np.abs(click)), 1e-12)
        for start in range(0, n - len(click), int(0.25 * sample_rate)):
            signal[start:start + len(click)] = click
        return np.clip(signal, -1, 1)
    raise ValueError(f"Unknown test signal: {kind}")


def _step_towards(u, v, max_angle):
    """Move unit vector u towards v along the great circle, by at most max_angle radians."""
    dot = np.clip(np.dot(u, v), -1.0, 1.0)
    angle = np.arccos(dot)
    if max_angle <= 0 or angle <= max_angle:
        return v
    if angle > np.pi - 1e-3:
        # Opposite directions: go around horizontally (or via the front, from a pole)
        w = np.cross([0.0, 0.0, 1.0], u)
        if np.linalg.norm(w) < 1e-6:
            w = np.array([1.0, 0.0, 0.0])
    else:
        w = v - dot * u
    w /= np.linalg.norm(w)
    return np.cos(max_angle) * u + np.sin(max_angle) * w


class PlaybackEngine:
    def __init__(self, spatial_data, block_size=512):
        self.spatializer = Spatializer(
            spatial_data["hrir_left"], spatial_data["hrir_right"],
            spatial_data["inverse_matrices"], spatial_data["triangles"], block_size,
            sample_rate=spatial_data["sample_rate"],
        )
        self.block_size = block_size
        self.sample_rate = spatial_data["sample_rate"]
        self.lock = threading.Lock()

        # Source signal and transport
        self.audio = np.zeros(block_size)
        self.audio_name = None
        self.position = 0
        self.playing = False
        self.loop = True

        # Output
        self.gain = 0.5
        self.muted = False
        self.peak_L = 0.0
        self.peak_R = 0.0
        self.clipped = False

        # Direction: the GUI sets the target, the callback moves `current` towards it
        self.target = direction_vector(0.0, 0.0)
        self.current = self.target.copy()
        self.max_speed_deg_s = 360.0  # 0 -> jump instantly
        self.trajectory = None        # trajectory.Trajectory to follow instead of the target
        self.fixed_direction = None   # unit vector that overrides both (game mode)

        # Recording of the processed output
        self.recording = False
        self._rec_L = []
        self._rec_R = []

        # Stream and profiling
        self.stream = None
        self.stream_error = None
        self.device_name = None
        self.block_ms = 0.0
        self.underruns = 0

    # ----- control (called from the GUI thread) -----

    def set_audio(self, samples, name):
        samples = np.asarray(samples, dtype=np.float64)
        if len(samples) == 0:
            samples = np.zeros(self.block_size, dtype=np.float64)
        remainder = len(samples) % self.block_size
        if remainder != 0:
            samples = np.pad(samples, (0, self.block_size - remainder))
        with self.lock:
            self.audio = samples
            self.audio_name = name
            self.position = 0

    def set_target(self, az, el):
        with self.lock:
            self.target = direction_vector(az, el)
            if not self.stream_active:
                self.current = self.target.copy()

    def set_playing(self, playing):
        with self.lock:
            self.playing = playing

    def stop(self):
        with self.lock:
            self.playing = False
            self.position = 0

    def seek(self, fraction):
        with self.lock:
            max_pos = max(0, len(self.audio) - self.block_size)
            pos = int(np.clip(fraction, 0.0, 1.0) * len(self.audio))
            self.position = min(pos - pos % self.block_size, max_pos)

    def set_option(self, name, value):
        """Change a rendering option ('mode' / 'crossfade') between blocks."""
        with self.lock:
            setattr(self.spatializer, name, value)

    def current_angles(self):
        with self.lock:
            return vector_to_angles(self.current)

    def locate_current(self):
        """Triangle and weights of the current direction (reuses the audio thread's result)."""
        with self.lock:
            if self.stream_active and self.spatializer.last_triangle is not None:
                return self.spatializer.last_triangle, self.spatializer.last_weights
            return self.spatializer.locate(*vector_to_angles(self.current))

    @property
    def progress(self):
        return self.position / max(len(self.audio), 1)

    @property
    def duration_s(self):
        return len(self.audio) / self.sample_rate

    @property
    def stream_active(self):
        return self.stream is not None and self.stream.active

    # ----- recording -----

    def start_recording(self):
        with self.lock:
            self._rec_L, self._rec_R = [], []
            self.recording = True

    def stop_recording(self):
        with self.lock:
            self.recording = False

    @property
    def recorded_seconds(self):
        return len(self._rec_L) * self.block_size / self.sample_rate

    def save_recording(self, output_path):
        with self.lock:
            if not self._rec_L:
                raise ValueError("Nothing was recorded")
            left = np.concatenate(self._rec_L)
            right = np.concatenate(self._rec_R)
        save_stereo(left, right, self.sample_rate, output_path)

    # ----- audio processing -----

    def render_next_block(self):
        """Produce the next stereo block. Runs on the audio thread (or offline in tests)."""
        start = time.perf_counter()
        L = self.block_size
        with self.lock:
            # 1. Next mono block (silence while paused, so filters and motion keep updating)
            block_time = self.position / self.sample_rate
            if self.playing:
                block = self.audio[self.position:self.position + L]
                if len(block) < L:
                    block = np.pad(block, (0, L - len(block)))
                self.position += L
                if self.position >= len(self.audio):
                    self.position = 0
                    if not self.loop:
                        self.playing = False
            else:
                block = np.zeros(L)

            # 2. Follow the path (timed by the playback position, so it matches an offline
            #    render), or move towards the user's target at the allowed speed
            if self.fixed_direction is not None:
                self.current = self.fixed_direction  # e.g. the hidden direction in the game
            elif self.trajectory is not None:
                self.current = self.trajectory.at(block_time)
            else:
                max_step = np.radians(self.max_speed_deg_s) * L / self.sample_rate
                self.current = _step_towards(self.current, self.target, max_step)

            # 3. Spatialize
            az, el = vector_to_angles(self.current)
            out_L, out_R = self.spatializer.process_block(block, az, el)
            out_L, out_R = self.gain * out_L, self.gain * out_R

            # Mute only silences the headphones, not the recording
            if self.recording and self.playing:
                self._rec_L.append(out_L.copy())
                self._rec_R.append(out_R.copy())
            if self.muted:
                out_L, out_R = 0.0 * out_L, 0.0 * out_R

        self.peak_L = max(np.max(np.abs(out_L)), 0.9 * self.peak_L)
        self.peak_R = max(np.max(np.abs(out_R)), 0.9 * self.peak_R)
        if max(self.peak_L, self.peak_R) > 1.0:
            self.clipped = True
        self.block_ms = 0.9 * self.block_ms + 0.1 * (time.perf_counter() - start) * 1000
        return np.clip(out_L, -1, 1), np.clip(out_R, -1, 1)

    def _callback(self, outdata, frames, time_info, status):
        if status.output_underflow:
            self.underruns += 1  # the sound card ran out of samples -> audible dropout
        if frames != self.block_size:
            outdata[:] = 0
            return
        out_L, out_R = self.render_next_block()
        outdata[:, 0] = out_L
        outdata[:, 1] = out_R

    def start_stream(self, device=None):
        """Open the output stream on `device` (sounddevice index), or the default output."""
        import sounddevice as sd

        # On Windows, WASAPI gives ~25 ms output latency (MME/DirectSound ~90-120 ms).
        # auto_convert lets it accept 44.1 kHz even when the device runs at 48/96 kHz.
        def settings_for(index):
            api = sd.query_hostapis(sd.query_devices(index)["hostapi"])["name"]
            return sd.WasapiSettings(auto_convert=True) if api == "Windows WASAPI" else None

        attempts = []
        if device is not None:
            attempts.append((device, settings_for(device)))
        for api in sd.query_hostapis():
            if api["name"] == "Windows WASAPI" and api["default_output_device"] >= 0:
                attempts.append((api["default_output_device"], sd.WasapiSettings(auto_convert=True)))
        attempts.append((None, None))  # system default device

        self.stream_error = None
        for device, extra in attempts:
            try:
                self.stream = sd.OutputStream(
                    device=device,
                    samplerate=self.sample_rate,
                    blocksize=self.block_size,
                    channels=2,
                    dtype="float32",
                    latency="low",
                    extra_settings=extra,
                    callback=self._callback,
                )
                self.stream.start()
                info = sd.query_devices(self.stream.device)
                self.device_name = f"{info['name']} ({sd.query_hostapis(info['hostapi'])['name']})"
                self.stream_error = None
                return None
            except Exception as exc:  # no sound card, unsupported rate, ...
                self.stream = None
                self.stream_error = str(exc)
        return self.stream_error

    def close(self):
        if self.stream is not None:
            try:
                self.stream.abort()
            except Exception:
                pass
            try:
                self.stream.close()
            except Exception:
                pass
            self.stream = None
