"""
Motion paths for the virtual source.

A Trajectory is a list of (time, direction) samples. Between samples the direction moves
along the great circle (slerp), so a path never cuts through the listener's head.
Paths come from presets, from a recorded mouse/keyboard gesture, or from keyframes,
and can be saved to / loaded from JSON.
"""
import json
from pathlib import Path

import numpy as np

from dsp_engine import Spatializer, direction_vector


def angles_of(vectors):
    """Unit vectors (N,3) -> azimuth (0..360) and elevation arrays, in degrees."""
    v = np.atleast_2d(vectors)
    az = np.degrees(np.arctan2(v[:, 1], v[:, 0])) % 360.0
    el = np.degrees(np.arcsin(np.clip(v[:, 2], -1.0, 1.0)))
    return az, el


def slerp(u, v, f):
    """Point at fraction f of the great-circle arc from unit vector u to v."""
    dot = np.clip(np.dot(u, v), -1.0, 1.0)
    angle = np.arccos(dot)
    if angle < 1e-6:
        return v
    if angle > np.pi - 1e-3:
        # Opposite points: the arc is ambiguous, go around horizontally (or via the front)
        w = np.cross([0.0, 0.0, 1.0], u)
        if np.linalg.norm(w) < 1e-6:
            w = np.array([1.0, 0.0, 0.0])
        w /= np.linalg.norm(w)
        return np.cos(f * angle) * u + np.sin(f * angle) * w
    return (np.sin((1 - f) * angle) * u + np.sin(f * angle) * v) / np.sin(angle)


class Trajectory:
    def __init__(self, times, vectors, loop=True, name="path"):
        times = np.asarray(times, dtype=np.float64)
        vectors = np.asarray(vectors, dtype=np.float64)
        if len(times) < 2:
            raise ValueError("A path needs at least two points")
        order = np.argsort(times, kind="stable")
        times, vectors = times[order], vectors[order]
        keep = np.concatenate([[True], np.diff(times) > 1e-6])  # drop duplicate time stamps
        self.times = times[keep] - times[0]
        self.vectors = vectors[keep] / np.linalg.norm(vectors[keep], axis=1, keepdims=True)
        self.loop = loop
        self.name = name

    @classmethod
    def from_angles(cls, times, az, el, loop=True, name="path"):
        return cls(times, direction_vector(np.asarray(az), np.asarray(el)).T, loop, name)

    @property
    def duration(self):
        return float(self.times[-1])

    def at(self, t):
        """Direction (unit vector) at time t seconds."""
        if self.loop and self.duration > 0:
            t = t % self.duration
        t = float(np.clip(t, 0.0, self.duration))
        i = int(np.clip(np.searchsorted(self.times, t, side="right") - 1, 0, len(self.times) - 2))
        span = self.times[i + 1] - self.times[i]
        return slerp(self.vectors[i], self.vectors[i + 1], (t - self.times[i]) / span)

    def sample(self, n=400):
        """Evenly spaced points along the path, for drawing."""
        return np.array([self.at(t) for t in np.linspace(0, self.duration, n)])

    # ----- JSON -----

    def to_dict(self):
        az, el = angles_of(self.vectors)
        return {"name": self.name, "loop": self.loop, "times": self.times.round(4).tolist(),
                "az": az.round(3).tolist(), "el": el.round(3).tolist()}

    @classmethod
    def from_dict(cls, d):
        return cls.from_angles(d["times"], d["az"], d["el"], d.get("loop", True), d.get("name", "path"))

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# ==========================================
# Presets
# ==========================================

PRESETS = {
    # name: parameters it uses (the GUI disables the others)
    "Circle": {"start_az", "elevation", "speed", "direction"},
    "Vertical bounce": {"start_az", "height", "speed"},
    "Spiral": {"start_az", "height", "speed", "direction"},
    "Left ↔ right (through the front)": {"elevation", "speed"},
    "Front ↔ back (over the head)": {"speed"},
}


def make_preset(name, start_az=0.0, elevation=0.0, speed=60.0, direction=1, height=60.0, dt=0.02):
    """Build a looping preset path.

    speed      angular speed of the source in degrees per second
    direction  +1 = counter-clockwise seen from above (towards the left first), -1 = clockwise
    height     elevation amplitude in degrees (bounce / spiral)
    """
    speed = max(float(speed), 1e-3)
    if name == "Circle":
        period = 360.0 / speed
        t = np.arange(0, period + dt / 2, dt)
        az = start_az + direction * speed * t
        el = np.full_like(t, elevation)
    elif name == "Vertical bounce":
        # Up and down on one azimuth: -height -> +height -> -height
        period = 4.0 * height / speed
        t = np.arange(0, period + dt / 2, dt)
        az = np.full_like(t, start_az)
        el = -height * np.cos(2 * np.pi * t / period)
    elif name == "Spiral":
        # Two turns around the head while rising from -height to +height and back down
        turn = 360.0 / speed
        t = np.arange(0, 2 * turn + dt / 2, dt)
        az = start_az + direction * speed * t
        el = -height * np.cos(np.pi * t / turn)
    elif name == "Left ↔ right (through the front)":
        # 90 (left) -> 0 (front) -> 270 (right) -> 0 -> 90; 360 degrees travelled per period
        period = 360.0 / speed
        t = np.arange(0, period + dt / 2, dt)
        az = 90.0 * np.cos(2 * np.pi * t / period)
        el = np.full_like(t, elevation)
    elif name == "Front ↔ back (over the head)":
        # Along the median plane: front -> above -> back -> above -> front
        period = 360.0 / speed
        t = np.arange(0, period + dt / 2, dt)
        theta = np.radians(90.0 - 90.0 * np.cos(2 * np.pi * t / period))  # 0 = front, pi = back
        vectors = np.column_stack([np.cos(theta), np.zeros_like(theta), np.sin(theta)])
        return Trajectory(t, vectors, loop=True, name=name)
    else:
        raise ValueError(f"Unknown preset: {name}")
    return Trajectory.from_angles(t, az, el, loop=True, name=name)


# ==========================================
# Offline rendering
# ==========================================

def render_along_path(spatial_data, samples, path, block_size=512, mode="barycentric", crossfade=True,
                      progress=None, delay_cache=None):
    """Spatialize a whole mono signal along a path (not real-time). Returns (left, right)."""
    fs = spatial_data["sample_rate"]
    s = Spatializer(spatial_data["hrir_left"], spatial_data["hrir_right"],
                    spatial_data["inverse_matrices"], spatial_data["triangles"], block_size,
                    sample_rate=fs)
    s.mode, s.crossfade = mode, crossfade
    if mode == "logmag":
        s.prepare_logmag(delay_cache)

    remainder = len(samples) % block_size
    if remainder:
        samples = np.pad(samples, (0, block_size - remainder))
    n_blocks = len(samples) // block_size
    left, right = np.zeros(len(samples)), np.zeros(len(samples))
    for b in range(n_blocks):
        start = b * block_size
        az, el = angles_of(path.at(start / fs))
        left[start:start + block_size], right[start:start + block_size] = \
            s.process_block(samples[start:start + block_size], az[0], el[0])
        if progress is not None and b % 200 == 0:
            progress(b / n_blocks)
    return left, right
