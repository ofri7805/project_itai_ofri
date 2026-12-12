"""
Runs the PlaybackEngine in its own process.

Python lets only one thread run Python code at a time (the GIL). In a single process, long
GUI operations (drawing thousands of points, layouts, dialogs) hold it and the audio callback
misses its deadline -> dropouts. In a separate process the audio has its own interpreter.

GUI -> audio:  continuous controls in a shared array (read by the callback on every block),
               one-off commands (load, play, seek, record, save...) through a queue.
audio -> GUI:  live state in the same shared array, results through an event queue.
"""
import multiprocessing as mp
import os
import queue
import sys
import time
from pathlib import Path

import numpy as np

FIELDS = [
    # written by the GUI
    "target_az", "target_el", "gain", "muted", "loop", "max_speed", "interp_mode", "crossfade",
    # written by the audio process
    "cur_az", "cur_el", "tri0", "tri1", "tri2", "w0", "w1", "w2", "peak_L", "peak_R", "clipped",
    "progress", "duration", "playing", "recording", "rec_seconds", "block_ms", "block_ms_max", "cpu_load", "underruns",
]
IDX = {name: i for i, name in enumerate(FIELDS)}

CACHE_DIR = Path(os.environ.get("APPDATA", Path.home())) / "SpatialAudioDemo" / "cache"
APP_DIR = (
    Path(sys.executable).resolve().parent
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parent
)
BUNDLED_CACHE_DIR = APP_DIR / "cache"


def delay_cache_path(sofa_path, n_fft):
    """Where the per-ear HRIR delays of a SOFA file are cached (they take seconds to compute).

    Checks a pre-bundled mtime-independent cache next to the app first (for instant first-run
    startup in portable lab distributions), then falls back to the user's APPDATA cache.
    """
    stat = os.stat(sofa_path)
    bundled = BUNDLED_CACHE_DIR / f"{Path(sofa_path).stem}_{stat.st_size}_n{n_fft}_delays.npy"
    if bundled.is_file():
        return str(bundled)
    return str(CACHE_DIR / f"{Path(sofa_path).stem}_{stat.st_size}_{int(stat.st_mtime)}_n{n_fft}_delays.npy")


def waveform_envelope(samples, bins=1200):
    bins = min(bins, len(samples))
    if bins == 0:
        return np.zeros(0)
    n = len(samples) // bins * bins
    env = np.abs(samples[:n]).reshape(bins, -1).max(axis=1)
    return env / max(env.max(), 1e-9)


# ==========================================
# Child process
# ==========================================

def _audio_main(sofa_path, block_size, state_buffer, commands, events, device=None):
    sys.setswitchinterval(0.0005)
    from audio_engine import PlaybackEngine, make_test_signal
    from dsp_engine import INTERPOLATION_MODES, direction_vector, vector_to_angles
    from import_export_audio import load_as_mono, resample
    from spatial_parser import load_spatial_data
    from scenes import is_scene_sound, make_scene, scene_sound
    from trajectory import Trajectory

    state = np.frombuffer(state_buffer, dtype=np.float64)

    class SharedEngine(PlaybackEngine):
        """PlaybackEngine that takes its controls from, and publishes its state to, shared memory."""

        def render_next_block(self):
            s = state
            target = (s[IDX["target_az"]], s[IDX["target_el"]])
            if target != self._last_target:
                self._last_target = target
                self.target = direction_vector(*target)
            self.gain = s[IDX["gain"]]
            self.muted = bool(s[IDX["muted"]])
            self.loop = bool(s[IDX["loop"]])
            self.max_speed_deg_s = s[IDX["max_speed"]]
            self.spatializer.mode = INTERPOLATION_MODES[int(s[IDX["interp_mode"]])]
            self.spatializer.crossfade = bool(s[IDX["crossfade"]])

            start = time.perf_counter()
            out = super().render_next_block()
            elapsed = (time.perf_counter() - start) * 1000

            s[IDX["cur_az"]], s[IDX["cur_el"]] = vector_to_angles(self.current)
            s[IDX["tri0"]:IDX["tri2"] + 1] = self.spatializer.last_triangle
            s[IDX["w0"]:IDX["w2"] + 1] = self.spatializer.last_weights
            s[IDX["peak_L"]], s[IDX["peak_R"]] = self.peak_L, self.peak_R
            s[IDX["clipped"]] = float(self.clipped)
            s[IDX["progress"]] = self.progress
            s[IDX["playing"]] = float(self.playing)
            s[IDX["rec_seconds"]] = self.recorded_seconds
            s[IDX["block_ms"]] = self.block_ms
            s[IDX["block_ms_max"]] = max(elapsed, 0.995 * s[IDX["block_ms_max"]])
            s[IDX["underruns"]] = self.underruns
            return out

    try:
        data = load_spatial_data(sofa_path)
        engine = SharedEngine(data, block_size)
        engine._last_target = None
        # Ready for the log-magnitude mode before the stream starts, so switching never stalls audio
        engine.spatializer.prepare_logmag(delay_cache_path(sofa_path, engine.spatializer.N))
        error = engine.start_stream(device)
    except Exception as exc:
        events.put(("fatal", f"{type(exc).__name__}: {exc}"))
        return

    events.put(("ready", {
        "az": data["az"], "el": data["el"], "triangles": data["triangles"],
        "sample_rate": engine.sample_rate, "error": error, "device": engine.device_name,
        "latency_ms": None if engine.stream is None else 1000 * engine.stream.latency,
    }))

    fs = engine.sample_rate
    requested_playing = False
    parent = mp.parent_process()
    while True:
        try:
            cmd, args = commands.get(timeout=0.02)
        except queue.Empty:
            cmd, args = None, ()

        try:
            if cmd == "quit":
                break
            elif cmd == "audio":
                path = Path(args[0])
                samples, sr = load_as_mono(path, target_sr=fs)
                if sr != fs:
                    samples, _ = resample(samples, sr, fs)
                engine.set_audio(samples, path.stem)
                state[IDX["duration"]] = engine.duration_s
                events.put(("audio_loaded", path.stem, waveform_envelope(samples), engine.duration_s))
            elif cmd == "test":
                # A test signal, or the sound of a scene by its short name (game sounds)
                samples = scene_sound(args[0], fs) if is_scene_sound(args[0]) else make_test_signal(args[0], fs)
                engine.set_audio(samples, args[0])
                state[IDX["duration"]] = engine.duration_s
                events.put(("audio_loaded", args[0], waveform_envelope(samples), engine.duration_s))
            elif cmd == "scene":
                # Sound plus its motion path; the GUI decides whether to follow the path
                samples, path = make_scene(args[0], fs)
                engine.set_audio(samples, args[0])
                state[IDX["duration"]] = engine.duration_s
                events.put(("audio_loaded", args[0], waveform_envelope(samples), engine.duration_s,
                            path.to_dict()))
            elif cmd == "play":
                requested_playing = bool(args[0])
                engine.set_playing(requested_playing)
            elif cmd == "stop":
                requested_playing = False
                engine.stop()
                state[IDX["progress"]] = 0.0
            elif cmd == "seek":
                engine.seek(args[0])
            elif cmd == "record":
                if args[0]:
                    engine.start_recording()
                else:
                    engine.stop_recording()
                state[IDX["recording"]] = float(engine.recording)
            elif cmd == "save":
                engine.save_recording(Path(args[0]))
                events.put(("saved", args[0]))
            elif cmd == "clear_clip":
                engine.clipped = False
            elif cmd == "fixed":
                engine.fixed_direction = None if args[0] is None else direction_vector(*args[0])
            elif cmd == "path":
                engine.trajectory = None if args[0] is None else Trajectory.from_dict(args[0])
        except Exception as exc:
            events.put(("error", f"{cmd}: {type(exc).__name__}: {exc}"))

        # The track ended (no loop): tell the GUI so it can reset the play button
        if requested_playing and not engine.playing:
            requested_playing = False
            events.put(("ended",))
        if engine.stream is not None:
            state[IDX["cpu_load"]] = engine.stream.cpu_load
        if parent is not None and not parent.is_alive():
            break

    engine.close()


# ==========================================
# GUI-side handle
# ==========================================

class AudioProcess:
    def __init__(self, sofa_path, block_size, settings, device=None):
        ctx = mp.get_context("spawn")
        self._buffer = ctx.RawArray("d", len(FIELDS))
        self.state = np.frombuffer(self._buffer, dtype=np.float64)
        for name, value in settings.items():
            self.set(name, value)
        self.commands = ctx.Queue()
        self.events = ctx.Queue()
        self._pending = []
        self.process = ctx.Process(
            target=_audio_main, args=(str(sofa_path), block_size, self._buffer, self.commands, self.events, device),
            daemon=True,
        )
        self.process.start()

    def set(self, name, value):
        self.state[IDX[name]] = float(value)

    def get(self, name):
        return float(self.state[IDX[name]])

    def send(self, cmd, *args):
        self.commands.put((cmd, args))

    def poll_events(self):
        events, self._pending = self._pending, []
        while True:
            try:
                events.append(self.events.get_nowait())
            except queue.Empty:
                return events

    def wait_for(self, kinds, timeout):
        """Block until one of the given events arrives (others are kept for poll_events)."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                event = self.events.get(timeout=0.05)
            except queue.Empty:
                continue
            if event[0] in kinds:
                return event
            self._pending.append(event)
        return None

    def close(self):
        if self.process.is_alive():
            self.send("quit")
            self.process.join(2.0)
        if self.process.is_alive():
            self.process.terminate()


# ==========================================
# Offline render (its own short-lived process)
# ==========================================

def _render_main(sofa_path, source, path_dict, output_path, block_size, options, events):
    """Render the whole input along a path to a WAV file, reporting progress."""
    try:
        from audio_engine import make_test_signal
        from dsp_engine import Spatializer
        from scenes import make_scene
        from import_export_audio import load_as_mono, resample, save_stereo
        from spatial_parser import load_spatial_data
        from trajectory import Trajectory, render_along_path

        events.put(("progress", 0.0, "Loading HRTF set…"))
        data = load_spatial_data(sofa_path)
        fs = data["sample_rate"]
        kind, value = source
        events.put(("progress", 0.0, "Loading input…"))
        if kind == "test":
            samples = make_test_signal(value, fs)
        elif kind == "scene":
            samples = make_scene(value, fs)[0]
        else:
            samples, sr = load_as_mono(Path(value), target_sr=fs)
            if sr != fs:
                samples, _ = resample(samples, sr, fs)

        path = Trajectory.from_dict(path_dict)
        left, right = render_along_path(
            data, samples, path, block_size, options["mode"], options["crossfade"],
            progress=lambda f: events.put(("progress", f, "Rendering…")),
            delay_cache=delay_cache_path(sofa_path, Spatializer.fft_size(block_size, data["hrir_left"].shape[0])))
        save_stereo(left, right, fs, Path(output_path))
        events.put(("done", str(output_path), len(left) / fs))
    except Exception as exc:
        events.put(("error", f"{type(exc).__name__}: {exc}"))


class RenderJob:
    def __init__(self, sofa_path, source, path_dict, output_path, block_size, options):
        ctx = mp.get_context("spawn")
        self.events = ctx.Queue()
        self.process = ctx.Process(
            target=_render_main,
            args=(str(sofa_path), source, path_dict, str(output_path), block_size, options, self.events),
            daemon=True,
        )
        self.process.start()

    def poll_events(self):
        events = []
        while True:
            try:
                events.append(self.events.get_nowait())
            except queue.Empty:
                return events

    def cancel(self):
        if self.process.is_alive():
            self.process.terminate()
