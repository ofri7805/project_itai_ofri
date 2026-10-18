"""
Realistic demo scenes: a synthesized sound together with the motion path it follows.

Every scene builds its sound and its path on the same timeline, so the sound is loud when it
is close (the mosquito at your ear, the helicopter overhead). The HRIRs are measured at one
distance, so closeness is faked with loudness (and, for the helicopter, air absorption and a
small Doppler shift) baked into the sound. Sounds and paths are periodic over the scene
length, so they loop without a seam.
"""
import hashlib
from dataclasses import dataclass

import numpy as np
from scipy import signal

from trajectory import Trajectory, angles_of

BLOCK = 512           # the engine loops audio in whole blocks: scene lengths are rounded to it
PATH_DT = 0.02        # path resolution in seconds
PEAK = 0.5            # same peak level as the test signals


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


# ==========================================
# Registry
# ==========================================

@dataclass
class Scene:
    sound: str        # short name of the sound (used by the game)
    build: object
    description: str


SCENES = {
    "Mosquito at your ears": Scene("Mosquito", _mosquito, "A mosquito whines into one ear, then the other."),
    "Helicopter flying over you": Scene("Helicopter", _helicopter,
                                        "Comes in from the front, passes right overhead, leaves behind you."),
}

# Sounds that make sense from a fixed hidden direction in the localization game
GAME_SOUNDS = ["Mosquito"]
_BY_SOUND = {scene.sound: title for title, scene in SCENES.items()}


def make_scene(title, fs):
    """Build a scene: (mono samples, looping Trajectory). Deterministic for a given title."""
    seed = int(hashlib.sha1(title.encode("utf-8")).hexdigest()[:8], 16)
    return SCENES[title].build(title, fs, np.random.default_rng(seed))


def is_scene_sound(name):
    return name in _BY_SOUND


def scene_sound(name, fs):
    """Only the sound of a scene, by its short name (e.g. "Mosquito")."""
    return make_scene(_BY_SOUND[name], fs)[0]
