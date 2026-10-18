"""
Realistic demo scenes: a synthesized sound together with the motion path it follows.

Every scene builds its sound and its path on the same timeline, so events happen where they
should (the clippers buzz while they are at your ear, the ping-pong ball clicks when it hits
the table). The HRIRs are measured at one distance, so closeness is faked with loudness
(and, for the helicopter, air absorption and a small Doppler shift) baked into the sound.
Sounds and paths are periodic over the scene length, so they loop without a seam.

The "voice" scene uses the Windows speech synthesizer (System.Speech) and is cached on disk.
"""
import hashlib
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from trajectory import Trajectory, angles_of

BLOCK = 512           # the engine loops audio in whole blocks: scene lengths are rounded to it
PATH_DT = 0.02        # path resolution in seconds
PEAK = 0.5            # same peak level as the test signals
CACHE_DIR = Path(os.environ.get("APPDATA", Path.home())) / "SpatialAudioDemo"


# ==========================================
# Helpers
# ==========================================

def _timeline(seconds, fs):
    n = max(1, round(seconds * fs / BLOCK)) * BLOCK
    return np.arange(n) / fs, n / fs


def _path_times(T):
    return np.linspace(0.0, T, int(round(T / PATH_DT)) + 1)


def _filt(x, kind, freq, fs, order=2):
    return signal.sosfilt(signal.butter(order, freq, btype=kind, fs=fs, output="sos"), x)


def _wave(t, T, rng, terms):
    """Smooth random curve made of harmonics of 1/T, so it repeats exactly every T seconds."""
    return sum(a * np.sin(2 * np.pi * k * t / T + rng.uniform(0, 2 * np.pi)) for k, a in terms)


def _whole_cycles(freq, fs):
    """Scale a frequency curve so it completes a whole number of cycles (seamless loop)."""
    cycles = np.sum(freq) / fs
    return freq * max(round(cycles), 1) / cycles


def _harmonic(phase, count, slope, rng):
    return sum(k ** -slope * np.sin(k * phase + rng.uniform(0, 2 * np.pi)) for k in range(1, count + 1))


def _decay(fs, seconds, tau):
    return np.exp(-np.arange(int(seconds * fs)) / (tau * fs))


def _resonance(fs, freqs, tau, seconds, rng):
    """Short struck sound: a few exponentially decaying partials."""
    t = np.arange(int(seconds * fs)) / fs
    return sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)) for f in freqs) * np.exp(-t / tau)


def _place(buffer, start_s, sound, fs, gain=1.0):
    i = int(start_s * fs)
    if i >= len(buffer):
        return
    n = min(len(sound), len(buffer) - i)
    buffer[i:i + n] += gain * sound[:n]


def _keyed(keys, t):
    """Keyframes (time, az, el, distance) -> az, el along the sphere and distance, at times t."""
    times = [k[0] for k in keys]
    path = Trajectory.from_angles(times, [k[1] for k in keys], [k[2] for k in keys], loop=False)
    az, el = angles_of(np.array([path.at(x) for x in t]))
    return az, el, np.interp(t, times, [k[3] for k in keys])


def _scaled(keys, T, length):
    """Stretch keyframe times written for `length` seconds to the real (block-rounded) length T."""
    return [(k[0] * T / length,) + tuple(k[1:]) for k in keys]


def _finish(sound, tp, az, el, title):
    sound = sound / max(np.max(np.abs(sound)), 1e-9) * PEAK
    return sound, Trajectory.from_angles(tp, az, el, loop=True, name=title)


# ==========================================
# Scenes
# ==========================================

def _bee(title, fs, rng):
    t, T = _timeline(24, fs)
    tp = _path_times(T)
    # Flight: circles the head ~5 times, sometimes reversing, rising and dipping, coming close
    w0 = 360.0 * 5 / T
    terms = [(2, 70.0), (3, 45.0), (5, 30.0), (7, 20.0)]
    phases = rng.uniform(0, 2 * np.pi, len(terms))
    az = w0 * tp + sum(-a * T / (2 * np.pi * k) * np.cos(2 * np.pi * k * tp / T + p)
                       for (k, a), p in zip(terms, phases))
    el_rng = np.random.default_rng(rng.integers(1 << 30))
    el = 12 + _wave(tp, T, el_rng, [(3, 20.0), (8, 9.0)])
    dist_rng = np.random.default_rng(rng.integers(1 << 30))
    dist = np.clip(0.9 + _wave(t, T, dist_rng, [(4, 0.45), (11, 0.2)]), 0.3, None)

    # Buzz: wing-beat fundamental ~230 Hz with harmonics, slight pitch wander and flutter
    f = 228.0 * (1 + _wave(t, T, rng, [(13, 0.035), (41, 0.015)]))
    phase = 2 * np.pi * np.cumsum(_whole_cycles(f, fs)) / fs
    buzz = _harmonic(phase, 20, 1.15, rng) * (1 + 0.12 * np.sin(2 * np.pi * 7 * t))
    buzz += 0.15 * _filt(rng.standard_normal(len(t)), "bandpass", (500, 4000), fs)
    return _finish(buzz / dist, tp, az, el, title)


def _mosquito(title, fs, rng):
    t, T = _timeline(18, fs)
    tp = _path_times(T)
    keys = _scaled([(0, 30, 35, 1.6), (2.5, 70, 10, 0.5), (4, 92, 3, 0.12), (6.5, 88, 0, 0.12),
                    (8, 140, 45, 0.9), (10, 230, 30, 0.7), (11.5, 268, 5, 0.12), (14, 272, 0, 0.12),
                    (16, 320, 30, 1.0), (18, 30, 35, 1.6)], T, 18)
    az, el, _ = _keyed(keys, tp)
    az += _wave(tp, T, rng, [(17, 4.0), (29, 3.0), (43, 2.0)])   # jittery flight
    el += _wave(tp, T, rng, [(19, 3.0), (37, 2.0)])
    dist = np.interp(t, [k[0] for k in keys], [k[3] for k in keys])

    f = 610.0 * (1 + _wave(t, T, rng, [(9, 0.02), (67, 0.01)]))
    phase = 2 * np.pi * np.cumsum(_whole_cycles(f, fs)) / fs
    whine = _harmonic(phase, 10, 1.4, rng) + 0.05 * _filt(rng.standard_normal(len(t)), "highpass", 2000, fs)
    return _finish(whine / dist, tp, az, el, title)


def _barber(title, fs, rng):
    t, T = _timeline(30, fs)
    tp = _path_times(T)
    s = T / 30
    keys = _scaled([
        (0, 95, 15, 0.3), (3.5, 180, 35, 0.3), (7, 265, 15, 0.25),              # scissors over the back
        (9, 300, 5, 0.15), (11, 255, 20, 0.15), (13, 285, 0, 0.15), (15, 265, 15, 0.2),  # clippers, right ear
        (18, 0, 75, 0.3), (21, 90, 10, 0.25),                                    # scissors over the top
        (23, 130, -10, 0.15), (25, 180, -20, 0.15), (27, 150, -5, 0.2),          # clippers, left / neck
        (27.5, 20, 40, 0.45), (29.5, 10, 40, 0.45), (30, 95, 15, 0.3),           # spray bottle in front
    ], T, 30)
    az, el, _ = _keyed(keys, tp)
    dist = np.interp(t, [k[0] for k in keys], [k[3] for k in keys])
    out = np.zeros(len(t))

    def snip():
        blade = _resonance(fs, rng.uniform(3500, 7500, 3), 0.008, 0.05, rng)
        click = np.zeros_like(blade)
        click[:40] = rng.standard_normal(40) * np.linspace(1, 0, 40)
        one = 0.7 * blade + 0.5 * click
        two = np.zeros(len(one) + int(0.025 * fs))
        two[:len(one)] += one
        two[int(0.025 * fs):] += 0.8 * one
        return two

    def scissors(start, end):
        x = start
        while x < end - 0.6:
            swish = _filt(rng.standard_normal(int(0.12 * fs)), "bandpass", (2000, 6000), fs) * np.hanning(int(0.12 * fs))
            _place(out, x, swish, fs, 0.12)
            for j in range(rng.integers(2, 5)):
                _place(out, x + 0.15 + j * rng.uniform(0.15, 0.22), snip(), fs, rng.uniform(0.7, 1.0))
            x += rng.uniform(0.8, 1.2)

    def clippers(start, end):
        i, j = int(start * s * fs), int(end * s * fs)
        tt = t[i:j] - t[i]
        motor = _harmonic(2 * np.pi * 100.0 * tt, 25, 0.9, rng)      # 100 Hz magnetic motor (50 Hz mains)
        rattle = _filt(rng.standard_normal(len(tt)), "bandpass", (2000, 5000), fs) * (1 + np.sin(2 * np.pi * 100 * tt))
        cutting = np.clip(1 + 2.8 * _filt(rng.standard_normal(len(tt)), "lowpass", 30, fs), 0.3, None)
        env = np.clip(np.minimum(tt / 0.12, (tt[-1] - tt) / 0.12), 0, 1)
        out[i:j] += (0.25 * motor + 0.35 * rattle) * cutting * env

    def spray(at):
        for k in range(2):
            n = int(0.28 * fs)
            burst = _filt(rng.standard_normal(n), "bandpass", (2000, 9000), fs) * np.exp(-np.arange(n) / (0.09 * fs))
            _place(out, at + k * 0.6, burst, fs, 0.8)

    scissors(0.2 * s, 7 * s)
    clippers(7.2, 14.8)
    scissors(15.2 * s, 21 * s)
    clippers(21.2, 26.8)
    spray(27.6 * s)
    return _finish(out / dist, tp, az, el, title)


def _footsteps(title, fs, rng):
    t, T = _timeline(24, fs)
    tp = _path_times(T)
    # Someone walks a full circle around you; the floor is below ear level
    az = 360.0 * tp / T
    el = -35 + _wave(tp, T, rng, [(2, 4.0)])
    out = np.zeros(len(t))
    steps = 44
    for n in range(steps):
        at = n * T / steps + rng.uniform(-0.02, 0.02)
        heel = (_filt(rng.standard_normal(int(0.08 * fs)), "lowpass", 300, fs) * _decay(fs, 0.08, 0.02)
                + 0.6 * np.sin(2 * np.pi * 70 * np.arange(int(0.08 * fs)) / fs) * _decay(fs, 0.08, 0.025))
        toe = _filt(rng.standard_normal(int(0.05 * fs)), "bandpass", (800, 3000), fs) * _decay(fs, 0.05, 0.012)
        foot = 1.0 if n % 2 else 0.85
        _place(out, max(at, 0), heel, fs, foot * rng.uniform(0.8, 1.0))
        _place(out, max(at, 0) + 0.07, toe, fs, 0.4 * foot)
    return _finish(out, tp, az, el, title)


def _helicopter(title, fs, rng):
    t, T = _timeline(24, fs)
    tp = _path_times(T)
    keys = _scaled([(0, 0, 5, 8), (4.5, 0, 40, 2.2), (6, 0, 88, 1.3), (7.5, 180, 40, 2.2),
                    (12, 180, 5, 8), (18, 270, 3, 10), (24, 0, 5, 8)], T, 24)
    az, el, _ = _keyed(keys, tp)
    dist = np.interp(t, [k[0] for k in keys], [k[3] for k in keys])
    approach = -np.gradient(dist) * fs                       # > 0 while coming closer
    doppler = 1 + 0.05 * np.tanh(approach / 2)

    blade_phase = np.cumsum(5.2 * doppler) / fs
    slap = _filt(rng.standard_normal(len(t)), "lowpass", 900, fs) * np.exp(-(blade_phase % 1.0) * 9)
    rumble = _filt(rng.standard_normal(len(t)), "lowpass", 120, fs)
    whine = 0.06 * np.sin(2 * np.pi * np.cumsum(1150 * doppler) / fs)
    near = 1.2 * slap + 0.6 * rumble + whine
    far = _filt(near, "lowpass", 450, fs)                    # air absorbs the highs over distance
    mix = np.clip((dist - 1.3) / 6, 0, 1)
    return _finish(((1 - mix) * near + mix * far) / dist, tp, az, el, title)


def _pingpong(title, fs, rng):
    t, T = _timeline(16, fs)
    crossings = 24
    dt = T / crossings
    keys, events = [], []
    for i in range(crossings):
        t0 = i * dt
        to_right = i % 2 == 0
        start, end, bounce = (75, 285, 325) if to_right else (285, 75, 35)
        keys += [(t0, start, -8, 1.8), (t0 + 0.45 * dt, 0, 5, 1.0), (t0 + 0.7 * dt, bounce, -35, 0.9)]
        events += [(t0, "hit", 1.8), (t0 + 0.7 * dt, "table", 0.9)]
    keys.append((T, 75, -8, 1.8))
    tp = _path_times(T)
    az, el, _ = _keyed(keys, tp)
    out = np.zeros(len(t))
    for at, kind, d in events:
        if kind == "hit":
            sound = (_resonance(fs, (1250, 2500, 3700), 0.012, 0.06, rng)
                     + 0.5 * _resonance(fs, (400,), 0.02, 0.06, rng))
        else:
            sound = (_resonance(fs, (2900, 4800), 0.006, 0.06, rng)
                     + 0.8 * _resonance(fs, (180,), 0.025, 0.06, rng))
        _place(out, at, sound, fs, rng.uniform(0.85, 1.0) / d)
    return _finish(out, tp, az, el, title)


def _phone(title, fs, rng):
    t, T = _timeline(12, fs)
    # British double ring (400 + 450 Hz) from a phone on a table behind you, to the right
    cadence = (t % 3.0)
    on = ((cadence < 0.4) | ((cadence > 0.6) & (cadence < 1.0))).astype(float)
    on = _filt(on, "lowpass", 60, fs)                        # soften the on/off edges
    tone = np.sin(2 * np.pi * 400 * t) + np.sin(2 * np.pi * 450 * t)
    ring = np.tanh(1.5 * tone) * on                          # small loudspeaker distortion
    ring = _filt(ring, "bandpass", (300, 3400), fs)
    tp = np.array([0.0, T])
    return _finish(ring, tp, [225.0, 225.0], [-20.0, -20.0], title)


VOICE_TOUR = [
    ("Hi! I'm standing right in front of you.", 0, 0, 1.0),
    ("Now I'm walking slowly around, to your left side.", 90, 0, 1.0),
    ("Now I'm right behind you. Don't turn around!", 180, 5, 1.0),
    ("And now I'm over here, on your right.", 270, 0, 1.0),
    ("Let me come a little closer to your right ear.", 280, 0, 0.4),
    ("Now I'm floating above your head.", 0, 70, 1.0),
    ("And I'm back in front of you. Can you hear where I am?", 0, 0, 1.0),
]


def _speak(sentences, fs, voice="Microsoft Zira Desktop"):
    """Synthesize each sentence with Windows System.Speech (cached as WAV files)."""
    cache = CACHE_DIR / "tts"
    key = hashlib.sha1(("|".join(sentences) + voice).encode("utf-8")).hexdigest()[:12]
    files = [cache / f"{key}_{i}.wav" for i in range(len(sentences))]
    if not all(f.exists() for f in files):
        cache.mkdir(parents=True, exist_ok=True)
        lines = ["Add-Type -AssemblyName System.Speech",
                 "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer",
                 f"try {{ $s.SelectVoice('{voice}') }} catch {{ }}",
                 "$s.Rate = -1"]
        for text, f in zip(sentences, files):
            lines += [f"$s.SetOutputToWaveFile('{f}')", "$s.Speak('{}')".format(text.replace("'", "''"))]
        lines.append("$s.Dispose()")
        script = cache / f"{key}.ps1"
        script.write_text("\n".join(lines), encoding="utf-8-sig")
        try:
            subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
                           check=True, capture_output=True, timeout=120)
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError("Windows speech synthesis (System.Speech) is not available") from exc
    clips = []
    for f in files:
        x, sr = sf.read(f, dtype="float64", always_2d=True)
        x = x.mean(axis=1)
        if sr != fs:
            x = signal.resample_poly(x, fs, sr)
        clips.append(x)
    return clips


def _voice(title, fs, rng):
    clips = _speak([s[0] for s in VOICE_TOUR], fs)
    gap, lead, tail = 0.7, 0.5, 1.5
    seconds = lead + sum(len(c) / fs for c in clips) + gap * (len(clips) - 1) + tail
    t, T = _timeline(seconds, fs)
    out = np.zeros(len(t))
    first = VOICE_TOUR[0]
    keys = [(0.0, first[1], first[2], first[3])]
    at = lead
    for i, (clip, (_, az, el, d)) in enumerate(zip(clips, VOICE_TOUR)):
        duration = len(clip) / fs
        if i > 0:
            # Walk from the previous spot to the new one during the first part of the sentence
            prev = VOICE_TOUR[i - 1]
            keys += [(at, prev[1], prev[2], prev[3]), (at + 0.7 * duration, az, el, d)]
        _place(out, at, clip, fs)
        at += duration + gap
    keys.append((T, first[1], first[2], first[3]))
    tp = _path_times(T)
    az, el, _ = _keyed(keys, tp)
    dist = np.interp(t, [k[0] for k in keys], [k[3] for k in keys])
    return _finish(out / dist, tp, az, el, title)


# ==========================================
# Registry
# ==========================================

@dataclass
class Scene:
    sound: str        # short name of the sound (used by the game)
    build: object
    description: str


SCENES = {
    "Bee buzzing around you": Scene("Bee", _bee, "A bee circles your head, dipping and coming close."),
    "Mosquito at your ears": Scene("Mosquito", _mosquito, "A mosquito whines into one ear, then the other."),
    "Barber: scissors and clippers": Scene("Barber", _barber,
                                           "Scissors over the back of your head, clippers at each ear, "
                                           "then a spray bottle in front."),
    "Footsteps walking around you": Scene("Footsteps", _footsteps, "Someone walks a full circle around you."),
    "Helicopter flying over you": Scene("Helicopter", _helicopter,
                                        "Comes in from the front, passes right overhead, leaves behind you."),
    "Ping-pong next to you": Scene("Ping-pong", _pingpong,
                                   "A rally between players on your left and right, ball bouncing in front."),
    "Phone ringing behind you": Scene("Phone", _phone, "A phone rings on a table behind you, to the right."),
    "Voice walking around you": Scene("Voice", _voice,
                                      "A person (Windows speech) walks around you and says where they are."),
}

# Sounds that make sense from a fixed hidden direction in the localization game
GAME_SOUNDS = ["Bee", "Mosquito", "Footsteps", "Phone", "Voice"]
_BY_SOUND = {scene.sound: title for title, scene in SCENES.items()}


def make_scene(title, fs):
    """Build a scene: (mono samples, looping Trajectory). Deterministic for a given title."""
    seed = int(hashlib.sha1(title.encode("utf-8")).hexdigest()[:8], 16)
    return SCENES[title].build(title, fs, np.random.default_rng(seed))


def is_scene_sound(name):
    return name in _BY_SOUND


def scene_sound(name, fs):
    """Only the sound of a scene, by its short name (e.g. "Bee")."""
    return make_scene(_BY_SOUND[name], fs)[0]
