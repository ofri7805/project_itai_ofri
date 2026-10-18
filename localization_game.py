"""
Sound localization game (also a blind listening test, metric 3 of the characterization doc).

Each game plays ROUNDS sounds from hidden random directions. For every sound the player marks
where they heard it; the score weights accuracy non-linearly, so close guesses count much more.
Results and high scores are kept in a JSON score book, and every round can be exported to CSV.
"""
import csv
import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from dsp_engine import direction_vector

ROUNDS = 5
MAX_POINTS = 1000

# name: elevation range (degrees) the hidden sounds are drawn from
DIFFICULTIES = {
    "Easy (ear level)": (0.0, 0.0),
    "Normal (-30° to +60°)": (-30.0, 60.0),
    "Hard (anywhere)": (-90.0, 90.0),
}

DEFAULT_SCORE_FILE = Path(os.environ.get("APPDATA", Path.home())) / "SpatialAudioDemo" / "localization_game.json"


def angular_error(az1, el1, az2, el2):
    """Great-circle angle between two directions, in degrees (0..180)."""
    dot = np.dot(direction_vector(az1, el1), direction_vector(az2, el2))
    return float(np.degrees(np.arccos(np.clip(dot, -1.0, 1.0))))


def points_for(error_deg):
    """Accuracy-weighted points: 1000 at 0°, ~880 at 10°, ~520 at 30°, ~160 at 60°, ~30 at 90°."""
    return int(round(MAX_POINTS * np.exp(-(error_deg / 40.0) ** 1.5)))


def is_front_back_confusion(truth_az, truth_el, guess_az, guess_el):
    """The guess is wrong, but close to the truth mirrored front-to-back (a classic HRTF illusion)."""
    mirrored_az = (180.0 - guess_az) % 360.0  # reflect across the left-right (frontal) plane
    return (angular_error(truth_az, truth_el, guess_az, guess_el) > 45.0
            and angular_error(truth_az, truth_el, mirrored_az, guess_el) < 30.0)


def random_directions(difficulty, n=ROUNDS, rng=None, min_separation=30.0):
    """n directions spread uniformly over the difficulty's elevation band, not too close to each other."""
    rng = rng or np.random.default_rng()
    lo, hi = DIFFICULTIES[difficulty]
    directions = []
    while len(directions) < n:
        az = float(rng.uniform(0.0, 360.0))
        # Uniform over the sphere's area: sin(elevation) is uniform
        el = float(np.degrees(np.arcsin(rng.uniform(np.sin(np.radians(lo)), np.sin(np.radians(hi))))))
        if all(angular_error(az, el, a, e) >= min_separation for a, e in directions[-1:]):
            directions.append((round(az, 1), round(el, 1)))
    return directions


@dataclass
class RoundResult:
    truth_az: float
    truth_el: float
    guess_az: float
    guess_el: float
    error: float
    points: int
    front_back: bool


class LocalizationGame:
    def __init__(self, difficulty, rng=None):
        self.difficulty = difficulty
        self.targets = random_directions(difficulty, ROUNDS, rng)
        self.results = []

    @property
    def round_number(self):
        """1-based number of the sound being guessed (or just revealed)."""
        return min(len(self.results) + 1, ROUNDS)

    @property
    def finished(self):
        return len(self.results) == ROUNDS

    @property
    def current_target(self):
        return self.targets[len(self.results)]

    def submit(self, guess_az, guess_el):
        truth_az, truth_el = self.current_target
        error = angular_error(truth_az, truth_el, guess_az, guess_el)
        result = RoundResult(truth_az, truth_el, round(guess_az, 1), round(guess_el, 1), round(error, 1),
                             points_for(error), is_front_back_confusion(truth_az, truth_el, guess_az, guess_el))
        self.results.append(result)
        return result

    @property
    def total(self):
        return sum(r.points for r in self.results)

    @property
    def mean_error(self):
        return float(np.mean([r.error for r in self.results])) if self.results else 0.0


class ScoreBook:
    """High scores per difficulty plus the full history of played rounds, stored as JSON."""

    KEEP = 10

    def __init__(self, path=DEFAULT_SCORE_FILE):
        self.path = Path(path)
        self.data = {"high_scores": {}, "history": []}
        try:
            self.data.update(json.loads(self.path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=1), encoding="utf-8")

    def high_scores(self, difficulty):
        return self.data["high_scores"].get(difficulty, [])

    def best(self, difficulty):
        scores = self.high_scores(difficulty)
        return scores[0]["score"] if scores else 0

    def record(self, game, sound):
        """Store a finished game. Returns (rank in the high-score table or None, is_new_best)."""
        date = datetime.now().strftime("%Y-%m-%d %H:%M")
        previous_best = self.best(game.difficulty)
        entry = {"score": game.total, "mean_error": round(game.mean_error, 1), "date": date, "sound": sound}
        table = sorted(self.high_scores(game.difficulty) + [entry], key=lambda e: -e["score"])
        rank = table.index(entry) + 1
        self.data["high_scores"][game.difficulty] = table[:self.KEEP]
        self.data["history"].append({"date": date, "difficulty": game.difficulty, "sound": sound,
                                     "score": game.total, "rounds": [asdict(r) for r in game.results]})
        self.save()
        return (rank if rank <= self.KEEP else None), game.total > previous_best

    def reset_high_scores(self):
        self.data["high_scores"] = {}
        self.save()

    def export_csv(self, path):
        """One row per played sound, for analysing localization accuracy (metric 3)."""
        fields = ["date", "difficulty", "sound", "round", "truth_az", "truth_el", "guess_az", "guess_el",
                  "error", "points", "front_back"]
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for game in self.data["history"]:
                for i, r in enumerate(game["rounds"], start=1):
                    writer.writerow({"date": game["date"], "difficulty": game["difficulty"],
                                     "sound": game["sound"], "round": i, **r})
        return sum(len(g["rounds"]) for g in self.data["history"])
