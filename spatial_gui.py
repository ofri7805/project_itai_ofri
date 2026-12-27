"""
Spatial Audio Demonstration System - interactive 3D GUI (PyQt6).

Run:  python spatial_gui.py

Coordinates follow the SOFA file: azimuth 0 = front, 90 = left, 180 = back, 270 = right;
elevation +90 = above the head, -90 = below.
"""
import re
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QPointF, QLineF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QBrush, QColor, QFont, QKeySequence, QPainter, QPalette, QPen, QPixmap, QPolygonF,
    QRadialGradient, QShortcut,
)
from PyQt6.QtWidgets import (
    QAbstractButton, QApplication, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QStyle,
    QListWidget, QProgressBar, QScrollArea,
    QFileDialog, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QMainWindow,
    QMessageBox, QPushButton, QRadioButton, QSizePolicy, QSlider, QTabWidget, QVBoxLayout,
    QWidget,
)

from audio_engine import TEST_SIGNALS
from audio_process import AudioProcess, RenderJob
from dsp_engine import INTERPOLATION_MODES, direction_vector
from import_export_audio import AUDIO_EXTENSIONS, INPUT_DIR, OUTPUT_DIR
from read_sofa import DEFAULT_SOFA
from scenes import GAME_SOUNDS, SCENES
from localization_game import DIFFICULTIES, MAX_POINTS, ROUNDS, LocalizationGame, ScoreBook
from trajectory import PRESETS, Trajectory, angles_of, make_preset, slerp

BLOCK_SIZE = 512
UI_REFRESH_MS = 30

# --- Colors ---
BG = QColor("#17181d")
PANEL = QColor("#22242b")
GRID = QColor("#4a4f5c")
TEXT = QColor("#d8dbe2")
MUTED = QColor("#8a90a0")
FRONT = QColor("#4cc9f0")
SOURCE = QColor("#ff6b5b")
TARGET = QColor("#ffd166")
TRIANGLE = QColor("#7ee081")
HEAD = QColor("#c9b8a6")
PATH = QColor("#b388ff")


def list_output_devices():
    """Stereo outputs, preferring WASAPI (low latency) on Windows."""
    try:
        import sounddevice as sd
        apis = [api["name"] for api in sd.query_hostapis()]
        devices = [(i, d) for i, d in enumerate(sd.query_devices()) if d["max_output_channels"] >= 2]
    except Exception:
        return []
    preferred = "Windows WASAPI" if "Windows WASAPI" in apis else None
    return [(i, d["name"]) for i, d in devices
            if preferred is None or apis[d["hostapi"]] == preferred]


def hint_label(text):
    label = QLabel(text)
    label.setWordWrap(True)
    label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
    label.setStyleSheet(f"color: {MUTED.name()};")
    return label


def with_alpha(color, alpha):
    c = QColor(color)
    c.setAlphaF(max(0.0, min(1.0, alpha)))
    return c


# ==========================================
# 3D sphere view
# ==========================================

class SphereView(QWidget):
    """Perspective view of the listener, the measurement sphere and the source.

    Left-drag on the sphere moves the source; right-drag (or left-drag outside the sphere)
    orbits the camera; the wheel zooms.
    """
    directionPicked = pyqtSignal(float, float)

    CAMERA_PRESETS = {
        "3D": (35.0, 22.0),
        "Front": (0.0, 8.0),
        "Top": (180.0, 89.0),
        "Side": (270.0, 0.0),
        "Behind listener": (180.0, 14.0),
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(420, 420)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)

        self.yaw, self.pitch = self.CAMERA_PRESETS["3D"]
        self.zoom = 1.0
        self.D = 4.0  # camera distance in sphere radii
        self._cam_goal = None
        self._cam_timer = QTimer(self, interval=16, timeout=self._animate_camera)

        self.points = np.zeros((0, 3))
        self.edges = np.zeros((0, 2), dtype=int)
        self.show_points = True
        self.show_mesh = False
        self.show_trail = True
        self.show_triangle = True

        self.target = direction_vector(0, 0)
        self.current = direction_vector(0, 0)
        self.target_angles = (0.0, 0.0)
        self.current_angles = (0.0, 0.0)
        self.tri_indices = None
        self.tri_weights = None
        self.trail = deque(maxlen=90)
        self.path_points = None
        self.path_name = None
        self.following = False
        self.game = None  # {"title", "truth" (unit vector or None), "result"} while a game is on

        self._drag_mode = None
        self._last_pos = None
        self._cache_key = None
        self._grid = self._build_grid()

    # ----- data -----

    def set_measurements(self, az, el, triangles):
        self.points = direction_vector(np.asarray(az), np.asarray(el)).T
        edges = np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
        self.edges = np.unique(np.sort(edges, axis=1), axis=0)
        self._cache_key = None
        self.update()

    def set_path(self, points, name=None):
        self.path_points = None if points is None else np.asarray(points)
        self.path_name = name
        self.update()

    def set_state(self, target_angles, current_angles, tri_indices, tri_weights):
        moved = not np.allclose(current_angles, self.current_angles)
        same = (not moved and np.allclose(target_angles, self.target_angles)
                and (tri_weights is None) == (self.tri_weights is None)
                and (tri_weights is None or np.allclose(tri_weights, self.tri_weights)))
        if same and self.trail:
            return
        self.target_angles, self.current_angles = target_angles, current_angles
        self.target = direction_vector(*target_angles)
        self.current = direction_vector(*current_angles)
        self.tri_indices, self.tri_weights = tri_indices, tri_weights
        if moved or not self.trail:
            self.trail.append(self.current.copy())
        self.update()

    def set_camera(self, name, animate=True):
        goal = self.CAMERA_PRESETS[name]
        if animate:
            self._cam_goal = goal
            self._cam_timer.start()
        else:
            self.yaw, self.pitch = goal
            self.update()

    def _animate_camera(self):
        goal_yaw, goal_pitch = self._cam_goal
        d_yaw = (goal_yaw - self.yaw + 180) % 360 - 180
        d_pitch = goal_pitch - self.pitch
        if abs(d_yaw) < 0.3 and abs(d_pitch) < 0.3:
            self.yaw, self.pitch = goal_yaw, goal_pitch
            self._cam_timer.stop()
        else:
            self.yaw += 0.2 * d_yaw
            self.pitch += 0.2 * d_pitch
        self.update()

    # ----- camera math -----

    def _basis(self):
        c = direction_vector(self.yaw, self.pitch)  # unit vector towards the camera
        f = -c
        right = np.cross(f, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, f)
        return c, f, right, up

    def _focal(self):
        return 0.82 * min(self.width(), self.height()) / 2 * self.zoom * np.sqrt(self.D ** 2 - 1)

    def _project(self, P):
        """World points (N,3) -> screen X, Y and 'facing' (dot with the camera direction)."""
        c, f, right, up = self._basis()
        F = self._focal()
        rel = np.atleast_2d(P) - self.D * c
        zc = rel @ f
        X = self.width() / 2 + (rel @ right) / zc * F
        Y = self.height() / 2 - (rel @ up) / zc * F
        return X, Y, np.atleast_2d(P) @ c

    def _pick(self, pos, clamp=False):
        """Screen position -> point on the unit sphere (None if the ray misses)."""
        c, f, right, up = self._basis()
        F = self._focal()
        sx = (pos.x() - self.width() / 2) / F
        sy = (self.height() / 2 - pos.y()) / F
        d = f + right * sx + up * sy
        d /= np.linalg.norm(d)
        O = self.D * c
        b = O @ d
        disc = b * b - (self.D ** 2 - 1)
        if disc < 0:
            if not clamp:
                return None
            disc = 0.0
        P = O + (-b - np.sqrt(disc)) * d
        return P / np.linalg.norm(P)

    # ----- mouse -----

    def mousePressEvent(self, event):
        self.setFocus()
        self._last_pos = event.position()
        if event.button() == Qt.MouseButton.LeftButton:
            P = self._pick(event.position())
            if P is not None:
                self._drag_mode = "source"
                self._emit_point(P)
                return
        self._drag_mode = "orbit"
        self._cam_timer.stop()

    def mouseMoveEvent(self, event):
        if self._drag_mode == "source":
            self._emit_point(self._pick(event.position(), clamp=True))
        elif self._drag_mode == "orbit":
            delta = event.position() - self._last_pos
            self.yaw = (self.yaw - 0.45 * delta.x()) % 360
            self.pitch = float(np.clip(self.pitch + 0.45 * delta.y(), -89, 89))
            self.update()
        self._last_pos = event.position()

    def mouseReleaseEvent(self, event):
        self._drag_mode = None
        self.update()  # re-render the static layers with antialiasing

    def wheelEvent(self, event):
        self.zoom = float(np.clip(self.zoom * 1.1 ** (event.angleDelta().y() / 120), 0.5, 3.0))
        self.update()

    def _emit_point(self, P):
        az = np.degrees(np.arctan2(P[1], P[0])) % 360
        el = np.degrees(np.arcsin(np.clip(P[2], -1, 1)))
        self.directionPicked.emit(float(az), float(el))

    # ----- drawing -----

    @staticmethod
    def _build_grid():
        lines = []
        t = np.radians(np.arange(0, 361, 3))
        for el in (-60, -30, 0, 30, 60):
            e = np.radians(el)
            P = np.column_stack([np.cos(e) * np.cos(t), np.cos(e) * np.sin(t), np.full_like(t, np.sin(e))])
            lines.append(("equator" if el == 0 else "lat", P))
        e = np.radians(np.arange(-90, 91, 3))
        for az in range(0, 360, 30):
            a = np.radians(az)
            P = np.column_stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
            lines.append(("front" if az == 0 else "meridian", P))
        return lines

    def _cached_geometry(self):
        """Screen geometry that only depends on the camera: rebuilt when the view moves."""
        key = self._cached_geometry_key()
        if key == self._cache_key:
            return self._cache
        thr = 1.0 / self.D
        front_pts, back_pts, mesh_lines = QPolygonF(), QPolygonF(), []
        if len(self.points):
            X, Y, facing = self._project(self.points)
            front = facing > thr
            front_pts = QPolygonF([QPointF(x, y) for x, y in zip(X[front], Y[front])])
            back_pts = QPolygonF([QPointF(x, y) for x, y in zip(X[~front], Y[~front])])
            if len(self.edges):
                a, b = self.edges[:, 0], self.edges[:, 1]
                visible = front[a] & front[b]
                mesh_lines = [QLineF(X[i], Y[i], X[j], Y[j]) for i, j in zip(a[visible], b[visible])]

        # Grid lines split into runs on the near / far side of the sphere
        grid_runs = []
        for kind, P in self._grid:
            X, Y, facing = self._project(P)
            vis = facing > thr
            start = 0
            for i in range(1, len(X) + 1):
                if i == len(X) or vis[i] != vis[start]:
                    if i - start > 1:
                        run = QPolygonF([QPointF(x, y) for x, y in zip(X[start:i], Y[start:i])])
                        grid_runs.append((kind, bool(vis[start]), run))
                    start = i
        self._cache_key = key
        self._cache = (front_pts, back_pts, mesh_lines, grid_runs)
        return self._cache

    def _static_layers(self):
        """Pre-render everything that only moves with the camera into two images.

        Drawing thousands of points every frame keeps the GIL busy and starves the audio
        callback, so it is done once per camera position and then just copied.
        """
        moving = self._drag_mode == "orbit" or self._cam_timer.isActive()
        key = (self._cached_geometry_key(), self.show_points, self.show_mesh, moving)
        if key == getattr(self, "_layers_key", None):
            return self._layers
        front_pts, back_pts, mesh_lines, grid_runs = self._cached_geometry()
        ratio = self.devicePixelRatioF()
        w, h = self.width(), self.height()

        def new_layer():
            img = QPixmap(int(w * ratio), int(h * ratio))
            img.setDevicePixelRatio(ratio)
            img.fill(Qt.GlobalColor.transparent)
            painter = QPainter(img)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            return img, painter

        back, p = new_layer()
        grad = QRadialGradient(w / 2, h / 2, max(w, h) / 1.4)
        grad.setColorAt(0, QColor("#252833"))
        grad.setColorAt(1, BG)
        p.fillRect(QRectF(0, 0, w, h), QBrush(grad))
        self._draw_grid(p, grid_runs, front=False)
        if self.show_points:
            p.setRenderHint(QPainter.RenderHint.Antialiasing, not moving)
            p.setPen(QPen(with_alpha(MUTED, 0.25), 1.6))
            p.drawPoints(back_pts)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._draw_horizontal_plane(p)
        p.end()

        front, p = new_layer()
        if self.show_mesh and mesh_lines:
            p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            p.setPen(QPen(with_alpha(GRID, 0.55), 1))
            p.drawLines(mesh_lines)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._draw_grid(p, grid_runs, front=True)
        if self.show_points:
            p.setRenderHint(QPainter.RenderHint.Antialiasing, not moving)
            p.setPen(QPen(with_alpha(MUTED, 0.75), 2.2))
            p.drawPoints(front_pts)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._draw_labels(p, 1.0 / self.D)
        p.end()

        self._layers_key, self._layers = key, (back, front)
        return self._layers

    def _cached_geometry_key(self):
        return (self.yaw, self.pitch, self.zoom, self.width(), self.height(), len(self.points))

    def paintEvent(self, event):
        back, front = self._static_layers()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        c, _, _, _ = self._basis()
        if self.game is not None:
            self._paint_game(p, c, back, front)
            p.end()
            return

        # Far side of the sphere, then things behind the head, the head, and the near side
        p.drawPixmap(0, 0, back)
        self._draw_path(p, c, behind=True)
        source_behind = self.current @ c < 0
        if self.show_trail:
            self._draw_trail(p, c, behind=True)
        if source_behind:
            if self.show_triangle:
                self._draw_triangle(p)
            self._draw_source(p)
        self._draw_head(p, c)
        p.drawPixmap(0, 0, front)
        self._draw_path(p, c, behind=False)
        if self.show_trail:
            self._draw_trail(p, c, behind=False)
        if self.show_triangle and not source_behind:
            self._draw_triangle(p)
        if source_behind:
            # Dashed ghost ring so the source stays findable behind the head / mesh
            X, Y, _ = self._project(self.current[None])
            p.setPen(QPen(with_alpha(SOURCE, 0.9), 1.5, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QPointF(X[0], Y[0]), 13, 13)
        else:
            self._draw_source(p)
        self._draw_overlay(p)
        p.end()

    def _draw_grid(self, p, grid_runs, front):
        for kind, near, run in grid_runs:
            if near != front:
                continue
            color, width = GRID, 1.0
            if kind == "equator":
                color, width = QColor("#6b7285"), 1.6
            elif kind == "front":
                color, width = FRONT, 1.6
            pen = QPen(with_alpha(color, 0.85 if front else 0.22), width)
            if not front:
                pen.setStyle(Qt.PenStyle.DotLine)
            p.setPen(pen)
            p.drawPolyline(run)

    def _draw_horizontal_plane(self, p):
        t = np.radians(np.arange(0, 361, 4))
        X, Y, _ = self._project(np.column_stack([np.cos(t), np.sin(t), np.zeros_like(t)]))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(with_alpha(FRONT, 0.05))
        p.drawPolygon(QPolygonF([QPointF(x, y) for x, y in zip(X, Y)]))
        p.setBrush(Qt.BrushStyle.NoBrush)

    def _draw_head(self, p, c):
        r_head = 0.2
        X0, Y0, _ = self._project(np.zeros((1, 3)))
        center = QPointF(X0[0], Y0[0])
        r_px = r_head * self._focal() / self.D

        nose = np.array([[0.27, 0, 0.0], [0.17, 0.07, 0.0], [0.17, -0.07, 0.0]])
        ears = [np.array([0, 0.205, 0.0]), np.array([0, -0.205, 0.0])]
        X, Y, _ = self._project(nose)
        nose_poly = QPolygonF([QPointF(x, y) for x, y in zip(X, Y)])
        nose_in_front = nose[0] @ c > 0

        def draw_ear(E, label):
            ex, ey, _ = self._project(E[None])
            p.setPen(QPen(QColor("#8c7b6a"), 1))
            p.setBrush(QColor("#b09e8c"))
            p.drawEllipse(QPointF(ex[0], ey[0]), r_px * 0.22, r_px * 0.3)
            p.setPen(with_alpha(TEXT, 0.9))
            p.setFont(QFont(self.font().family(), 8, QFont.Weight.Bold))
            p.drawText(QRectF(ex[0] - 10, ey[0] - 8, 20, 16), Qt.AlignmentFlag.AlignCenter, label)

        for E, label in zip(ears, ("L", "R")):
            if E @ c <= 0:
                draw_ear(E, label)
        if not nose_in_front:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(FRONT.darker(140))
            p.drawPolygon(nose_poly)

        g = QRadialGradient(center - QPointF(r_px * 0.35, r_px * 0.35), r_px * 1.4)
        g.setColorAt(0, HEAD.lighter(115))
        g.setColorAt(1, HEAD.darker(160))
        p.setPen(QPen(HEAD.darker(180), 1))
        p.setBrush(QBrush(g))
        p.drawEllipse(center, r_px, r_px)

        if nose_in_front:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(FRONT)
            p.drawPolygon(nose_poly)
        for E, label in zip(ears, ("L", "R")):
            if E @ c > 0:
                draw_ear(E, label)
        p.setBrush(Qt.BrushStyle.NoBrush)

    def _draw_labels(self, p, thr):
        labels = [("Front", (1.18, 0, 0)), ("Back", (-1.18, 0, 0)), ("Left", (0, 1.18, 0)),
                  ("Right", (0, -1.18, 0)), ("Up", (0, 0, 1.15)), ("Down", (0, 0, -1.15))]
        p.setFont(QFont(self.font().family(), 9, QFont.Weight.DemiBold))
        for text, P in labels:
            X, Y, facing = self._project(np.array([P]))
            color = FRONT if text == "Front" else TEXT
            p.setPen(with_alpha(color, 0.95 if facing[0] > -0.2 else 0.35))
            p.drawText(QRectF(X[0] - 30, Y[0] - 9, 60, 18), Qt.AlignmentFlag.AlignCenter, text)

    def _draw_trail(self, p, c, behind):
        """Draw the trail segments that are behind (or in front of) the head."""
        if len(self.trail) < 2:
            return
        trail = np.array(self.trail)
        X, Y, _ = self._project(trail)
        jumps = np.sum(trail[1:] * trail[:-1], axis=1) < np.cos(np.radians(20))
        seg_behind = (trail[1:] + trail[:-1]) @ c < 0
        n = len(X)
        for i in range(1, n):
            if jumps[i - 1] or seg_behind[i - 1] != behind:
                continue  # instant jumps would draw a chord through the sphere
            p.setPen(QPen(with_alpha(SOURCE, 0.6 * i / n), 2.0))
            p.drawLine(QPointF(X[i - 1], Y[i - 1]), QPointF(X[i], Y[i]))

    def _draw_triangle(self, p):
        if self.tri_indices is None or not len(self.points):
            return
        P = self.points[np.asarray(self.tri_indices)]
        X, Y, _ = self._project(P)
        poly = QPolygonF([QPointF(x, y) for x, y in zip(X, Y)])
        p.setPen(QPen(TRIANGLE, 1.5))
        p.setBrush(with_alpha(TRIANGLE, 0.25))
        p.drawPolygon(poly)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(TRIANGLE)
        for x, y, wgt in zip(X, Y, self.tri_weights):
            p.drawEllipse(QPointF(x, y), 2 + 5 * wgt, 2 + 5 * wgt)
        p.setBrush(Qt.BrushStyle.NoBrush)

    def _draw_source(self, p):
        cur, tgt = self.current, self.target
        floor = np.array([cur[0], cur[1], 0.0])
        X, Y, facing = self._project(np.array([np.zeros(3), cur, floor, tgt]))
        center, src, flr, tg = (QPointF(X[i], Y[i]) for i in range(4))
        behind = facing[1] < 0
        alpha = 0.45 if behind else 1.0

        # Ray from the head, and a drop line to the horizontal plane (depth cue)
        p.setPen(QPen(with_alpha(SOURCE, 0.55 * alpha), 2))
        p.drawLine(center, src)
        dash = QPen(with_alpha(SOURCE, 0.5 * alpha), 1.2, Qt.PenStyle.DashLine)
        p.setPen(dash)
        p.drawLine(src, flr)
        p.drawLine(center, flr)

        # Target ring (where the user pointed) when the source is still on its way
        if np.dot(cur, tgt) < 0.9999:
            p.setPen(QPen(TARGET, 2))
            p.drawEllipse(tg, 9, 9)

        g = QRadialGradient(src - QPointF(3, 3), 14)
        g.setColorAt(0, with_alpha(SOURCE.lighter(140), alpha))
        g.setColorAt(1, with_alpha(SOURCE.darker(130), alpha))
        p.setPen(QPen(with_alpha(QColor("white"), 0.8 * alpha), 1.5))
        p.setBrush(QBrush(g))
        p.drawEllipse(src, 10, 10)
        p.setBrush(Qt.BrushStyle.NoBrush)

    def _paint_game(self, p, c, back, front):
        """Game mode: only the player's guess, plus the real direction once it is revealed."""
        guess, truth = self.current, self.game["truth"]
        arc = None if truth is None else np.array([slerp(guess, truth, f) for f in np.linspace(0, 1, 60)])
        markers = [(guess, TARGET, "You")] + ([] if truth is None else [(truth, TRIANGLE, "Sound")])
        p.drawPixmap(0, 0, back)
        if arc is not None:
            self._draw_curve(p, c, arc, TRIANGLE, behind=True)
        for vec, color, label in markers:
            if vec @ c < 0:
                self._draw_marker(p, vec, color, label, behind=True)
        self._draw_head(p, c)
        p.drawPixmap(0, 0, front)
        if arc is not None:
            self._draw_curve(p, c, arc, TRIANGLE, behind=False)
        for vec, color, label in markers:
            if vec @ c >= 0:
                self._draw_marker(p, vec, color, label, behind=False)
        self._draw_overlay(p)

    def _draw_marker(self, p, vec, color, label, behind):
        X, Y, _ = self._project(vec[None])
        pt = QPointF(X[0], Y[0])
        alpha = 0.45 if behind else 1.0
        p.setPen(QPen(with_alpha(QColor("white"), 0.8 * alpha), 1.5))
        p.setBrush(with_alpha(color, alpha))
        p.drawEllipse(pt, 9, 9)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(with_alpha(color, alpha))
        p.setFont(QFont(self.font().family(), 9, QFont.Weight.Bold))
        p.drawText(QRectF(pt.x() + 13, pt.y() - 9, 70, 18),
                   Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, label)

    def _draw_curve(self, p, c, P, color, behind, width=2.2):
        """Polyline on the sphere, only the segments behind (or in front of) the head."""
        X, Y, _ = self._project(P)
        seg_behind = (P[1:] + P[:-1]) @ c < 0
        pen = QPen(with_alpha(color, 0.4 if behind else 0.95), 1.5 if behind else width)
        if behind:
            pen.setStyle(Qt.PenStyle.DashLine)
        p.setPen(pen)
        run = QPolygonF()
        for i in range(1, len(X)):
            if seg_behind[i - 1] == behind:
                if not len(run):
                    run.append(QPointF(X[i - 1], Y[i - 1]))
                run.append(QPointF(X[i], Y[i]))
            elif len(run):
                p.drawPolyline(run)
                run = QPolygonF()
        if len(run):
            p.drawPolyline(run)

    def _draw_path(self, p, c, behind):
        """Draw the part of the motion path that is behind (or in front of) the head."""
        P = self.path_points
        if P is None or len(P) < 2:
            return
        X, Y, _ = self._project(P)
        seg_behind = (P[1:] + P[:-1]) @ c < 0
        pen = QPen(with_alpha(PATH, 0.4 if behind else 0.95), 1.5 if behind else 2.2)
        if behind:
            pen.setStyle(Qt.PenStyle.DashLine)
        p.setPen(pen)
        run = QPolygonF()
        for i in range(1, len(X)):
            if seg_behind[i - 1] == behind:
                if not len(run):
                    run.append(QPointF(X[i - 1], Y[i - 1]))
                run.append(QPointF(X[i], Y[i]))
            elif len(run):
                p.drawPolyline(run)
                run = QPolygonF()
        if len(run):
            p.drawPolyline(run)
        if (P[0] @ c < 0) == behind:
            # Start of the path
            p.setBrush(with_alpha(PATH, 0.4 if behind else 1.0))
            p.drawEllipse(QPointF(X[0], Y[0]), 4, 4)
            p.setBrush(Qt.BrushStyle.NoBrush)

    def _draw_overlay(self, p):
        az, el = self.current_angles
        taz, tel = self.target_angles
        if self.game is not None:
            lines = [self.game["title"], f"Your guess  az {az:6.1f}°   el {el:+6.1f}°"]
            if self.game["result"]:
                lines.append(self.game["result"])
        else:
            lines = [f"Source   az {az:6.1f}°   el {el:+6.1f}°"]
            if abs((taz - az + 180) % 360 - 180) > 0.05 or abs(tel - el) > 0.05:
                lines.append(f"Target   az {taz:6.1f}°   el {tel:+6.1f}°")
            if self.tri_weights is not None:
                lines.append("HRIR weights  " + " / ".join(f"{w:.2f}" for w in self.tri_weights))
            if self.following and self.path_name:
                lines.append(f"Following    {self.path_name}")
        p.setFont(QFont("Consolas", 10))
        width = max(300, max(p.fontMetrics().horizontalAdvance(line) for line in lines) + 24)
        box = QRectF(12, 12, width, 20 * len(lines) + 12)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(with_alpha(PANEL, 0.85))
        p.drawRoundedRect(box, 6, 6)
        p.setPen(TEXT)
        for i, line in enumerate(lines):
            p.drawText(QPointF(22, 32 + 20 * i), line)

        p.setFont(QFont(self.font().family(), 8))
        p.setPen(with_alpha(MUTED, 0.9))
        p.drawText(QRectF(10, self.height() - 24, self.width() - 20, 18), Qt.AlignmentFlag.AlignCenter,
                   "Left-drag on sphere: move source  ·  Right-drag / drag outside: rotate view  ·  Wheel: zoom")


# ==========================================
# 2D views
# ==========================================

class _PlaneView(QWidget):
    """Shared base for the top (azimuth) and side (elevation) views."""
    directionPicked = pyqtSignal(float, float)

    def __init__(self, title, parent=None):
        super().__init__(parent)
        self.title = title
        self.setMinimumSize(240, 220)
        self.target = (0.0, 0.0)
        self.current = (0.0, 0.0)
        self.answer = None        # (az, el) of the real sound, shown after a game guess
        self.guess_mode = False   # game: the marker is the player's guess
        self._dragging = False

    def set_state(self, target, current):
        self.target, self.current = target, current
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._pick(event.position())

    def mouseMoveEvent(self, event):
        if self._dragging:
            self._pick(event.position())

    def mouseReleaseEvent(self, event):
        self._dragging = False

    def _frame(self, p):
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), BG)
        p.setPen(MUTED)
        p.setFont(QFont(self.font().family(), 9, QFont.Weight.DemiBold))
        p.drawText(QRectF(8, 4, self.width() - 16, 18), Qt.AlignmentFlag.AlignLeft, self.title)

    def _source_dot(self, p, pt, color, ring=False):
        if ring:
            p.setPen(QPen(color, 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(pt, 8, 8)
        else:
            p.setPen(QPen(QColor("white"), 1.2))
            p.setBrush(color)
            p.drawEllipse(pt, 7, 7)
            p.setBrush(Qt.BrushStyle.NoBrush)


class TopView(_PlaneView):
    """Azimuth dial seen from above: front is up, the listener's left is left."""

    def __init__(self, parent=None):
        super().__init__("Top view — azimuth (rings = elevation)", parent)
        self.path_angles = None
        self.setToolTip(
            "Top-down projection of the 3D unit sphere (fixed 1.2 m distance).\n"
            "Outer rim = ear level (0°); dotted inner rings = ±30° and ±60° elevation."
        )

    def set_path(self, az, el):
        self.path_angles = None if az is None else (np.asarray(az), np.asarray(el))
        self.update()

    def _geom(self):
        R = min(self.width(), self.height() - 28) / 2 - 26
        return self.width() / 2, 24 + (self.height() - 24) / 2, R

    def _to_screen(self, az, el, R=None):
        cx, cy, R0 = self._geom()
        R = R0 if R is None else R
        r = R * np.cos(np.radians(el))
        a = np.radians(az)
        return QPointF(cx - r * np.sin(a), cy - r * np.cos(a))

    def _pick(self, pos):
        cx, cy, _ = self._geom()
        az = np.degrees(np.arctan2(cx - pos.x(), cy - pos.y())) % 360
        self.directionPicked.emit(float(az), float(self.target[1]))

    def wheelEvent(self, event):
        step = 5.0 * np.sign(event.angleDelta().y())
        self.directionPicked.emit(float((self.target[0] + step) % 360), float(self.target[1]))

    def paintEvent(self, event):
        p = QPainter(self)
        self._frame(p)
        cx, cy, R = self._geom()

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(PANEL)
        p.drawEllipse(QPointF(cx, cy), R, R)
        # Elevation rings: a source at elevation e is drawn at radius cos(e)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setFont(QFont(self.font().family(), 7))
        for el in (30, 60):
            p.setPen(QPen(with_alpha(GRID, 0.8), 1, Qt.PenStyle.DotLine))
            r = R * np.cos(np.radians(el))
            p.drawEllipse(QPointF(cx, cy), r, r)
            lbl_pt = self._to_screen(315, el, R)
            p.setPen(with_alpha(MUTED, 0.85))
            p.drawText(QRectF(lbl_pt.x() - 16, lbl_pt.y() - 8, 32, 14),
                       Qt.AlignmentFlag.AlignCenter, f"±{el}°")
        p.setPen(QPen(GRID, 1.5))
        p.drawEllipse(QPointF(cx, cy), R, R)

        p.setFont(QFont(self.font().family(), 8))
        for az in range(0, 360, 10):
            major = az % 30 == 0
            a = self._to_screen(az, 0, R)
            b = self._to_screen(az, 0, R - (9 if major else 4))
            p.setPen(QPen(FRONT if az == 0 else GRID, 1.5 if major else 1))
            p.drawLine(a, b)
            if major:
                t = self._to_screen(az, 0, R + 14)
                p.setPen(FRONT if az == 0 else MUTED)
                p.drawText(QRectF(t.x() - 16, t.y() - 8, 32, 16), Qt.AlignmentFlag.AlignCenter, f"{az}°")

        # Head from above
        hr = R * 0.16
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(FRONT)
        p.drawPolygon(QPolygonF([QPointF(cx, cy - hr * 1.45), QPointF(cx - hr * 0.35, cy - hr * 0.8),
                                 QPointF(cx + hr * 0.35, cy - hr * 0.8)]))
        p.setBrush(QColor("#b09e8c"))
        p.drawEllipse(QPointF(cx - hr, cy), hr * 0.22, hr * 0.38)
        p.drawEllipse(QPointF(cx + hr, cy), hr * 0.22, hr * 0.38)
        p.setBrush(HEAD)
        p.drawEllipse(QPointF(cx, cy), hr, hr)
        p.setPen(TEXT)
        p.drawText(QRectF(cx - hr - 22, cy - 8, 14, 16), Qt.AlignmentFlag.AlignCenter, "L")
        p.drawText(QRectF(cx + hr + 8, cy - 8, 14, 16), Qt.AlignmentFlag.AlignCenter, "R")

        if self.path_angles is not None:
            p.setPen(QPen(with_alpha(PATH, 0.9), 2))
            p.drawPolyline(QPolygonF([self._to_screen(a, e) for a, e in zip(*self.path_angles)]))

        color = TARGET if self.guess_mode else SOURCE
        src = self._to_screen(*self.current)
        p.setPen(QPen(with_alpha(color, 0.6), 2))
        p.drawLine(QPointF(cx, cy), src)
        if self.target != self.current:
            self._source_dot(p, self._to_screen(*self.target), TARGET, ring=True)
        if self.answer is not None:
            answer = self._to_screen(*self.answer)
            p.setPen(QPen(with_alpha(TRIANGLE, 0.8), 1.5, Qt.PenStyle.DashLine))
            p.drawLine(src, answer)
            self._source_dot(p, answer, TRIANGLE)
        self._source_dot(p, src, color)
        p.end()


class ElevationView(_PlaneView):
    """Side view facing the source's azimuth: up is up, the source direction is to the right."""

    def __init__(self, parent=None):
        super().__init__("Side view — elevation", parent)

    def _geom(self):
        R = min(self.width() - 90, (self.height() - 24) / 2 - 30)
        return 40.0, 24 + (self.height() - 24) / 2, R

    def _to_screen(self, el, R=None):
        cx, cy, R0 = self._geom()
        R = R0 if R is None else R
        e = np.radians(el)
        return QPointF(cx + R * np.cos(e), cy - R * np.sin(e))

    def _pick(self, pos):
        cx, cy, _ = self._geom()
        el = np.degrees(np.arctan2(cy - pos.y(), max(pos.x() - cx, 1e-3)))
        self.directionPicked.emit(float(self.target[0]), float(np.clip(el, -90, 90)))

    def wheelEvent(self, event):
        step = 5.0 * np.sign(event.angleDelta().y())
        self.directionPicked.emit(float(self.target[0]), float(np.clip(self.target[1] + step, -90, 90)))

    def paintEvent(self, event):
        p = QPainter(self)
        self._frame(p)
        cx, cy, R = self._geom()

        rect = QRectF(cx - R, cy - R, 2 * R, 2 * R)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(PANEL)
        p.drawPie(rect, -90 * 16, 180 * 16)
        p.setPen(QPen(GRID, 1.5))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawArc(rect, -90 * 16, 180 * 16)
        p.drawLine(QPointF(cx, cy - R), QPointF(cx, cy + R))

        p.setFont(QFont(self.font().family(), 8))
        for el in range(-90, 91, 15):
            major = el % 30 == 0
            a, b = self._to_screen(el, R), self._to_screen(el, R - (9 if major else 4))
            p.setPen(QPen(FRONT if el == 0 else GRID, 1.5 if major else 1))
            p.drawLine(a, b)
            if major:
                t = self._to_screen(el, R + 17)
                p.setPen(FRONT if el == 0 else MUTED)
                p.drawText(QRectF(t.x() - 18, t.y() - 8, 36, 16), Qt.AlignmentFlag.AlignCenter,
                           f"{el:+d}°" if el else "0°")
        p.setPen(QPen(with_alpha(FRONT, 0.5), 1, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(cx, cy), self._to_screen(0, R))

        # Head profile, nose towards the source azimuth
        hr = R * 0.15
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(FRONT)
        p.drawPolygon(QPolygonF([QPointF(cx + hr * 1.35, cy), QPointF(cx + hr * 0.8, cy - hr * 0.35),
                                 QPointF(cx + hr * 0.8, cy + hr * 0.3)]))
        p.setBrush(HEAD)
        p.drawEllipse(QPointF(cx, cy), hr, hr)

        color = TARGET if self.guess_mode else SOURCE
        src = self._to_screen(self.current[1])
        p.setPen(QPen(with_alpha(color, 0.6), 2))
        p.drawLine(QPointF(cx, cy), src)
        if abs(self.target[1] - self.current[1]) > 0.05:
            self._source_dot(p, self._to_screen(self.target[1]), TARGET, ring=True)
        if self.answer is not None:
            self._source_dot(p, self._to_screen(self.answer[1]), TRIANGLE)
        self._source_dot(p, src, color)
        p.end()


class WaveformView(QWidget):
    """Waveform overview of the loaded signal; click or drag to seek."""
    seekRequested = pyqtSignal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(46)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.envelope = np.zeros(0)
        self.progress = 0.0
        self._dragging = False

    def set_envelope(self, envelope):
        self.envelope = np.asarray(envelope)
        self.update()

    def set_progress(self, progress):
        if abs(progress - self.progress) > 1e-4:
            self.progress = progress
            self.update()

    def mousePressEvent(self, event):
        self._dragging = True
        self.seekRequested.emit(float(np.clip(event.position().x() / self.width(), 0, 1)))

    def mouseMoveEvent(self, event):
        if self._dragging:
            self.seekRequested.emit(float(np.clip(event.position().x() / self.width(), 0, 1)))

    def mouseReleaseEvent(self, event):
        self._dragging = False

    def paintEvent(self, event):
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), PANEL)
        if len(self.envelope):
            mid = h / 2
            x_play = self.progress * w
            n = len(self.envelope)
            for i, v in enumerate(self.envelope):
                x = i / n * w
                p.setPen(with_alpha(SOURCE if x <= x_play else MUTED, 0.9))
                p.drawLine(QPointF(x, mid - v * (mid - 3)), QPointF(x, mid + v * (mid - 3)))
            p.setPen(QPen(QColor("white"), 1.5))
            p.drawLine(QPointF(x_play, 0), QPointF(x_play, h))
        else:
            p.setPen(MUTED)
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No signal loaded")
        p.end()


class LevelMeter(QWidget):
    """Stereo peak meter in dBFS with a clip indicator (click to reset)."""
    clipReset = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(160, 36)
        self.levels = (0.0, 0.0)
        self.clipped = False

    def set_levels(self, left, right, clipped):
        self.levels, self.clipped = (left, right), clipped
        self.update()

    def mousePressEvent(self, event):
        self.clipReset.emit()

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), BG)
        p.setFont(QFont(self.font().family(), 7))
        bar_w = self.width() - 52
        for row, (label, lvl) in enumerate(zip("LR", self.levels)):
            y = 4 + row * 15
            db = 20 * np.log10(max(lvl, 1e-6))
            frac = np.clip((db + 60) / 60, 0, 1)
            p.setPen(MUTED)
            p.drawText(QRectF(0, y, 12, 12), Qt.AlignmentFlag.AlignCenter, label)
            p.fillRect(QRectF(14, y, bar_w, 11), PANEL)
            color = QColor("#7ee081") if db < -12 else QColor("#ffd166") if db < -3 else QColor("#ff6b5b")
            p.fillRect(QRectF(14, y, bar_w * frac, 11), color)
        p.setBrush(QColor("#ff3b30") if self.clipped else PANEL)
        p.setPen(MUTED)
        p.drawRoundedRect(QRectF(self.width() - 32, 6, 30, 22), 4, 4)
        p.drawText(QRectF(self.width() - 32, 6, 30, 22), Qt.AlignmentFlag.AlignCenter, "CLIP")
        p.end()


# ==========================================
# Main window
# ==========================================

class MainWindow(QMainWindow):
    def __init__(self, score_file=None):
        super().__init__()
        self.setWindowTitle("Spatial Audio Demonstration System")
        self.resize(1480, 900)

        self.audio = None           # AudioProcess (the DSP runs in its own process)
        self.ready = False          # audio process finished loading the SOFA file
        self.stream_ok = False
        self.sample_rate = 44100
        self.sofa_path = None
        self.signal_name = None
        self.target_az, self.target_el = 0.0, 0.0
        self.recording_saved = True
        self.path = None            # trajectory.Trajectory shown in the views / followed by the engine
        self.keyframes = []         # (time, az, el)
        self._gesture = []
        self.render_job = None
        self.game = None            # LocalizationGame while a game is running
        self.game_phase = None      # "guess" or "reveal"
        self._game_restore = None
        self.scorebook = ScoreBook(score_file) if score_file else ScoreBook()

        self._build_ui()
        self._build_shortcuts()
        self.gesture_timer = QTimer(self, interval=33, timeout=self._sample_gesture)
        self._populate_songs()

        self.timer = QTimer(self, interval=UI_REFRESH_MS, timeout=self._refresh)
        self.timer.start()

        if DEFAULT_SOFA.is_file():
            self.load_sofa(DEFAULT_SOFA)
        else:
            self.statusBar().showMessage("Default SOFA file not found — load one from the Audio tab.")

    # ----- UI construction -----

    def _build_ui(self):
        self.sphere = SphereView()
        self.top_view = TopView()
        self.elev_view = ElevationView()
        for view in (self.sphere, self.top_view, self.elev_view):
            view.directionPicked.connect(self.apply_target)

        views_col = QVBoxLayout()
        views_col.addWidget(self.top_view, 3)
        views_col.addWidget(self.elev_view, 2)

        tabs = QTabWidget()
        tabs.addTab(self._build_position_tab(), "Position")
        tabs.addTab(self._build_path_tab(), "Path")
        tabs.addTab(self._build_game_tab(), "Game")
        tabs.addTab(self._build_audio_tab(), "Audio")
        tabs.addTab(self._build_render_tab(), "Settings")
        tabs.setFixedWidth(360)

        top = QHBoxLayout()
        top.addWidget(self.sphere, 1)
        side = QWidget()
        side.setLayout(views_col)
        side.setFixedWidth(300)
        top.addWidget(side)
        top.addWidget(tabs)

        root = QVBoxLayout()
        root.addLayout(top, 1)
        root.addWidget(self._build_transport())
        central = QWidget()
        central.setLayout(root)
        self.setCentralWidget(central)

        self.sofa_label = QLabel("No SOFA loaded")
        self.statusBar().addPermanentWidget(self.sofa_label)

        # Keyboard focus stays on the 3D view so the shortcuts keep working
        for w in self.findChildren(QAbstractButton) + self.findChildren(QSlider):
            w.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        for w in self.findChildren(QComboBox):
            w.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
            w.activated.connect(lambda *_: self.sphere.setFocus())
        self.sphere.setFocus()

    def _build_position_tab(self):
        page = QWidget()
        lay = QVBoxLayout(page)

        box = QGroupBox("Source direction")
        form = QGridLayout(box)
        self.az_slider = QSlider(Qt.Orientation.Horizontal, minimum=0, maximum=3599)
        self.az_spin = QDoubleSpinBox(minimum=0.0, maximum=359.9, decimals=1, singleStep=1.0,
                                      wrapping=True, suffix="°")
        self.el_slider = QSlider(Qt.Orientation.Horizontal, minimum=-900, maximum=900)
        self.el_spin = QDoubleSpinBox(minimum=-90.0, maximum=90.0, decimals=1, singleStep=1.0, suffix="°")
        self.az_slider.valueChanged.connect(lambda v: self.apply_target(v / 10, self.target_el))
        self.az_spin.valueChanged.connect(lambda v: self.apply_target(v, self.target_el))
        self.el_slider.valueChanged.connect(lambda v: self.apply_target(self.target_az, v / 10))
        self.el_spin.valueChanged.connect(lambda v: self.apply_target(self.target_az, v))
        form.addWidget(QLabel("Azimuth"), 0, 0)
        form.addWidget(self.az_slider, 0, 1)
        form.addWidget(self.az_spin, 0, 2)
        form.addWidget(QLabel("Elevation"), 1, 0)
        form.addWidget(self.el_slider, 1, 1)
        form.addWidget(self.el_spin, 1, 2)
        hint = QLabel("0° = front, 90° = left, 180° = back, 270° = right")
        hint.setStyleSheet(f"color: {MUTED.name()};")
        form.addWidget(hint, 2, 0, 1, 3)
        lay.addWidget(box)

        presets = QGroupBox("Quick positions")
        grid = QGridLayout(presets)
        layout_presets = [
            ("Front-left", 45, 0, 0, 0), ("Front", 0, 0, 0, 1), ("Front-right", 315, 0, 0, 2),
            ("Left", 90, 0, 1, 0), ("Above", None, 90, 1, 1), ("Right", 270, 0, 1, 2),
            ("Back-left", 135, 0, 2, 0), ("Back", 180, 0, 2, 1), ("Back-right", 225, 0, 2, 2),
            ("Below", None, -90, 3, 1),
        ]
        for text, az, el, r, c in layout_presets:
            btn = QPushButton(text)
            btn.clicked.connect(lambda _, a=az, e=el: self.apply_target(self.target_az if a is None else a, e))
            grid.addWidget(btn, r, c)
        lay.addWidget(presets)

        constraints = QGroupBox("Constraints")
        cf = QFormLayout(constraints)
        self.lock_az = QCheckBox("Lock azimuth (move only up/down)")
        self.lock_el = QCheckBox("Lock elevation (move only around)")
        self.lock_az.toggled.connect(lambda on: (self.az_slider.setEnabled(not on), self.az_spin.setEnabled(not on)))
        self.lock_el.toggled.connect(lambda on: (self.el_slider.setEnabled(not on), self.el_spin.setEnabled(not on)))
        self.step_combo = QComboBox()
        for label, step in (("Free", 0), ("1°", 1), ("5°", 5), ("15°", 15), ("30°", 30), ("45°", 45)):
            self.step_combo.addItem(label, step)
        cf.addRow(self.lock_az)
        cf.addRow(self.lock_el)
        cf.addRow("Angle step", self.step_combo)
        lay.addWidget(constraints)

        keys = QLabel(
            "<b>Keyboard</b><br>"
            "← / → &nbsp; azimuth ±5° (Shift: ±1°)<br>"
            "↑ / ↓ &nbsp; elevation ±5° (Shift: ±1°)<br>"
            "Home &nbsp; reset to front<br>"
            "Space &nbsp; play / pause<br>"
            "1–5 &nbsp; camera presets"
        )
        keys.setStyleSheet(f"color: {MUTED.name()};")
        lay.addWidget(keys)
        lay.addStretch()
        return page

    def _build_path_tab(self):
        page = QWidget()
        lay = QVBoxLayout(page)

        def hint(text):
            label = QLabel(text)
            label.setWordWrap(True)
            label.setStyleSheet(f"color: {MUTED.name()};")
            return label

        current = QGroupBox("Current path")
        cl = QGridLayout(current)
        self.path_label = QLabel("No path yet: make one below.")
        self.path_label.setWordWrap(True)
        self.follow_check = QCheckBox("Follow the path while playing")
        self.follow_check.toggled.connect(self._follow_toggled)
        self.path_loop_check = QCheckBox("Loop the path")
        self.path_loop_check.setChecked(True)
        self.path_loop_check.toggled.connect(self._path_loop_changed)
        save_btn = QPushButton("Save path…")
        save_btn.clicked.connect(self._save_path)
        load_btn = QPushButton("Load path…")
        load_btn.clicked.connect(self._load_path)
        cl.addWidget(self.path_label, 0, 0, 1, 2)
        cl.addWidget(self.follow_check, 1, 0, 1, 2)
        cl.addWidget(self.path_loop_check, 2, 0, 1, 2)
        cl.addWidget(save_btn, 3, 0)
        cl.addWidget(load_btn, 3, 1)
        cl.addWidget(hint("The path is timed by the playback position, so seeking the song "
                          "also moves the source along the path."), 4, 0, 1, 2)
        lay.addWidget(current)

        preset = QGroupBox("Preset path")
        pf = QFormLayout(preset)
        self.preset_combo = QComboBox()
        self.preset_combo.addItems(PRESETS)
        self.preset_start = QDoubleSpinBox(minimum=0.0, maximum=359.0, decimals=0, wrapping=True, suffix="°")
        self.preset_el = QDoubleSpinBox(minimum=-90.0, maximum=90.0, decimals=0, suffix="°")
        self.preset_speed = QDoubleSpinBox(minimum=5.0, maximum=720.0, decimals=0, value=60.0, suffix=" °/s")
        self.preset_dir = QComboBox()
        self.preset_dir.addItem("Left first (counter-clockwise)", 1)
        self.preset_dir.addItem("Right first (clockwise)", -1)
        self.preset_height = QDoubleSpinBox(minimum=5.0, maximum=90.0, decimals=0, value=60.0, suffix="°")
        self._preset_fields = {"start_az": self.preset_start, "elevation": self.preset_el,
                               "speed": self.preset_speed, "direction": self.preset_dir,
                               "height": self.preset_height}
        self.preset_combo.currentTextChanged.connect(self._preset_fields_enabled)
        create_btn = QPushButton("Create path")
        create_btn.clicked.connect(self._create_preset)
        pf.addRow("Shape", self.preset_combo)
        pf.addRow("Start azimuth", self.preset_start)
        pf.addRow("Elevation", self.preset_el)
        pf.addRow("Speed", self.preset_speed)
        pf.addRow("Direction", self.preset_dir)
        pf.addRow("Height (±)", self.preset_height)
        pf.addRow(create_btn)
        self._preset_fields_enabled(self.preset_combo.currentText())
        lay.addWidget(preset)

        gesture = QGroupBox("Record a gesture")
        gl = QVBoxLayout(gesture)
        gl.addWidget(hint("Press record, then move the source any way you like (3D view, top view, "
                          "sliders, arrow keys). The motion, with its timing, becomes the path."))
        self.gesture_btn = QPushButton("● Record gesture")
        self.gesture_btn.setCheckable(True)
        self.gesture_btn.toggled.connect(self._toggle_gesture)
        self.gesture_label = QLabel("")
        gl.addWidget(self.gesture_btn)
        gl.addWidget(self.gesture_label)
        lay.addWidget(gesture)

        keys = QGroupBox("Keyframes")
        kl = QGridLayout(keys)
        kl.addWidget(hint("Place the source, pick a time and add a keyframe. Between keyframes the "
                          "source moves along the sphere. Click a keyframe to jump to it."), 0, 0, 1, 3)
        self.key_list = QListWidget()
        self.key_list.setFixedHeight(110)
        self.key_list.itemClicked.connect(self._keyframe_clicked)
        self.key_time = QDoubleSpinBox(minimum=0.0, maximum=3600.0, decimals=1, singleStep=0.5, suffix=" s")
        add_btn = QPushButton("Add current position at")
        add_btn.clicked.connect(self._add_keyframe)
        remove_btn = QPushButton("Remove")
        remove_btn.clicked.connect(self._remove_keyframe)
        clear_btn = QPushButton("Clear")
        clear_btn.clicked.connect(self._clear_keyframes)
        build_btn = QPushButton("Make path from keyframes")
        build_btn.clicked.connect(self._path_from_keyframes)
        kl.addWidget(self.key_list, 1, 0, 1, 3)
        kl.addWidget(add_btn, 2, 0, 1, 2)
        kl.addWidget(self.key_time, 2, 2)
        kl.addWidget(remove_btn, 3, 0)
        kl.addWidget(clear_btn, 3, 1)
        kl.addWidget(build_btn, 4, 0, 1, 3)
        lay.addWidget(keys)

        render = QGroupBox("Render to file")
        rl = QVBoxLayout(render)
        rl.addWidget(hint("Spatializes the whole selected input (Audio tab) along the path and saves "
                          "a stereo WAV. Runs offline in the background; playback keeps working."))
        self.render_btn = QPushButton("Render to WAV…")
        self.render_btn.clicked.connect(self._render_path)
        self.render_progress = QProgressBar(minimum=0, maximum=1000, value=0)
        self.render_progress.setTextVisible(False)
        self.render_label = QLabel("")
        self.render_label.setWordWrap(True)
        rl.addWidget(self.render_btn)
        rl.addWidget(self.render_progress)
        rl.addWidget(self.render_label)
        lay.addWidget(render)
        lay.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(page)
        return scroll

    def _build_game_tab(self):
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setSpacing(6)

        play = QGroupBox("Where is the sound?")
        gl = QGridLayout(play)
        gl.setContentsMargins(10, 14, 10, 10)
        gl.addWidget(hint_label(
            f"{ROUNDS} sounds play from hidden random directions. Move your marker where you hear "
            f"each sound and press Confirm (or Enter). Up to {MAX_POINTS} pts/round. Use headphones."), 0, 0, 1, 2)
        self.game_difficulty = QComboBox()
        self.game_difficulty.addItems(DIFFICULTIES)
        self.game_difficulty.setCurrentIndex(1)
        self.game_difficulty.currentTextChanged.connect(self._show_records)
        self.game_sound = QComboBox()
        self.game_sound.addItems(list(TEST_SIGNALS) + GAME_SOUNDS)
        self.game_sound.setCurrentText("Noise bursts")
        self.game_start_btn = QPushButton("Start game")
        self.game_start_btn.clicked.connect(self._start_or_quit_game)
        self.game_status = QLabel("Press Start to play.")
        self.game_status.setWordWrap(True)
        self.game_status.setStyleSheet("font-size: 13px; font-weight: 600;")
        self.game_action_btn = QPushButton("Confirm guess")
        self.game_action_btn.setMinimumHeight(34)
        self.game_action_btn.setEnabled(False)
        self.game_action_btn.clicked.connect(self._game_action)
        self.game_result = QLabel("")
        self.game_result.setWordWrap(True)
        self.game_score = QLabel("")
        gl.addWidget(QLabel("Difficulty"), 1, 0)
        gl.addWidget(self.game_difficulty, 1, 1)
        gl.addWidget(QLabel("Sound"), 2, 0)
        gl.addWidget(self.game_sound, 2, 1)
        gl.addWidget(self.game_start_btn, 3, 0, 1, 2)
        gl.addWidget(self.game_status, 4, 0, 1, 2)
        gl.addWidget(self.game_action_btn, 5, 0, 1, 2)
        gl.addWidget(self.game_result, 6, 0, 1, 2)
        gl.addWidget(self.game_score, 7, 0, 1, 2)
        lay.addWidget(play)

        last = QGroupBox("This game")
        ll = QVBoxLayout(last)
        ll.setContentsMargins(10, 10, 10, 8)
        self.last_game_list = QListWidget()
        self.last_game_list.setFixedHeight(84)
        ll.addWidget(self.last_game_list)
        lay.addWidget(last)

        records = QGroupBox("High scores")
        rl = QGridLayout(records)
        rl.setContentsMargins(10, 10, 10, 8)
        self.best_label = QLabel("")
        self.records_list = QListWidget()
        self.records_list.setFixedHeight(62)
        export_btn = QPushButton("Export all results (CSV)…")
        export_btn.clicked.connect(self._export_results)
        reset_btn = QPushButton("Reset high scores…")
        reset_btn.clicked.connect(self._reset_records)
        rl.addWidget(self.best_label, 0, 0, 1, 2)
        rl.addWidget(self.records_list, 1, 0, 1, 2)
        rl.addWidget(export_btn, 2, 0)
        rl.addWidget(reset_btn, 2, 1)
        rl.addWidget(hint_label("Every round is logged to CSV (true vs. guessed direction, error, F/B mix-ups)."),
                     3, 0, 1, 2)
        lay.addWidget(records)
        lay.addStretch()
        self._show_records()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(page)
        return scroll

    def _build_audio_tab(self):
        page = QWidget()
        lay = QVBoxLayout(page)

        src = QGroupBox("Input signal")
        sl = QGridLayout(src)
        self.scene_radio = QRadioButton("Realistic scene (sound + motion)")
        self.song_radio = QRadioButton("Song file")
        self.test_radio = QRadioButton("Test signal")
        self.song_radio.setChecked(True)
        group = QButtonGroup(page)
        group.addButton(self.scene_radio)
        group.addButton(self.song_radio)
        group.addButton(self.test_radio)
        self.scene_combo = QComboBox()
        self.scene_combo.addItems(SCENES)
        self.scene_desc = hint_label(SCENES[self.scene_combo.currentText()].description)
        self.scene_combo.currentTextChanged.connect(lambda t: self.scene_desc.setText(SCENES[t].description))
        self.song_combo = QComboBox()
        self.song_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse_song)
        self.test_combo = QComboBox()
        self.test_combo.addItems(TEST_SIGNALS)
        sl.addWidget(self.scene_radio, 0, 0, 1, 2)
        sl.addWidget(self.scene_combo, 1, 0, 1, 2)
        sl.addWidget(self.scene_desc, 2, 0, 1, 2)
        sl.addWidget(self.song_radio, 3, 0, 1, 2)
        sl.addWidget(self.song_combo, 4, 0)
        sl.addWidget(browse, 4, 1)
        sl.addWidget(self.test_radio, 5, 0, 1, 2)
        sl.addWidget(self.test_combo, 6, 0, 1, 2)
        note = QLabel("Broadband test signals (noise bursts, clicks) are the easiest to localize.")
        note.setWordWrap(True)
        note.setStyleSheet(f"color: {MUTED.name()};")
        sl.addWidget(note, 7, 0, 1, 2)
        self.scene_radio.toggled.connect(lambda on: on and self._select_source())
        self.scene_combo.activated.connect(self._scene_chosen)
        self.song_radio.toggled.connect(lambda on: on and self._select_source())
        self.test_radio.toggled.connect(lambda on: on and self._select_source())
        self.song_combo.activated.connect(lambda *_: self.song_radio.isChecked() and self._select_source())
        self.test_combo.activated.connect(self._test_signal_chosen)
        lay.addWidget(src)

        out = QGroupBox("Output device")
        ol = QVBoxLayout(out)
        self.device_combo = QComboBox()
        self.device_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.device_combo.addItem("System default", None)
        for index, name in list_output_devices():
            self.device_combo.addItem(name, index)
        self.device_combo.activated.connect(self._device_chosen)
        ol.addWidget(self.device_combo)
        lay.addWidget(out)

        sofa = QGroupBox("HRTF set (SOFA)")
        sfl = QVBoxLayout(sofa)
        self.sofa_name = QLabel("—")
        self.sofa_name.setWordWrap(True)
        load_sofa_btn = QPushButton("Load SOFA file…")
        load_sofa_btn.clicked.connect(self._browse_sofa)
        sfl.addWidget(self.sofa_name)
        sfl.addWidget(load_sofa_btn)
        lay.addWidget(sofa)

        rec = QGroupBox("Recording (what you hear)")
        rl = QGridLayout(rec)
        self.rec_btn = QPushButton("● Record")
        self.rec_btn.setCheckable(True)
        self.rec_btn.toggled.connect(self._toggle_recording)
        self.rec_label = QLabel("0.0 s recorded")
        self.save_btn = QPushButton("Save recording…")
        self.save_btn.clicked.connect(self._save_recording)
        rl.addWidget(self.rec_btn, 0, 0)
        rl.addWidget(self.rec_label, 0, 1)
        rl.addWidget(self.save_btn, 1, 0, 1, 2)
        lay.addWidget(rec)
        lay.addStretch()
        return page

    def _build_render_tab(self):
        page = QWidget()
        lay = QVBoxLayout(page)

        motion = QGroupBox("Motion")
        ml = QGridLayout(motion)
        self.speed_slider = QSlider(Qt.Orientation.Horizontal, minimum=0, maximum=1440, value=360)
        self.speed_label = QLabel()
        self.speed_slider.valueChanged.connect(self._speed_changed)
        ml.addWidget(QLabel("Max speed"), 0, 0)
        ml.addWidget(self.speed_slider, 0, 1)
        ml.addWidget(self.speed_label, 0, 2)
        speed_hint = QLabel("The source glides towards the point you choose. 0 = jump instantly.")
        speed_hint.setWordWrap(True)
        speed_hint.setStyleSheet(f"color: {MUTED.name()};")
        ml.addWidget(speed_hint, 1, 0, 1, 3)
        lay.addWidget(motion)

        dsp = QGroupBox("HRTF rendering")
        dl = QVBoxLayout(dsp)
        self.mode_radios = {
            "logmag": QRadioButton("Log-magnitude + ITD (minimum phase)"),
            "barycentric": QRadioButton("Mix 3 measured HRIRs (time domain)"),
            "nearest": QRadioButton("Nearest measured HRIR only"),
        }
        self.mode_radios["logmag"].setChecked(True)
        for name, radio in self.mode_radios.items():
            radio.toggled.connect(lambda on, n=name: on and self._set("interp_mode", INTERPOLATION_MODES.index(n)))
        self.crossfade_check = QCheckBox("Crossfade between filters (anti-click)")
        self.crossfade_check.setChecked(True)
        self.crossfade_check.toggled.connect(lambda on: self._set("crossfade", on))
        for w in (*self.mode_radios.values(), self.crossfade_check):
            dl.addWidget(w)
        ab = hint_label(
            "A/B listening tip: play Pink noise at az 90°, el +7.5° (mid-gap between rings) "
            "to hear Log-magnitude vs. time-domain HRIR mixing. For crossfade clicks, set "
            "Max speed = 0 (instant jump) and click between Left (90°) and Right (270°)."
        )
        dl.addWidget(ab)
        lay.addWidget(dsp)

        view = QGroupBox("3D view")
        vl = QGridLayout(view)
        for i, name in enumerate(SphereView.CAMERA_PRESETS):
            btn = QPushButton(f"{i + 1}  {name}")
            btn.clicked.connect(lambda _, n=name: self.sphere.set_camera(n))
            vl.addWidget(btn, i // 2, i % 2)
        row = (len(SphereView.CAMERA_PRESETS) + 1) // 2
        toggles = [("Measurement points", "show_points", True), ("Triangle mesh", "show_mesh", False),
                   ("Motion trail", "show_trail", True), ("Active triangle", "show_triangle", True)]
        for i, (text, attr, default) in enumerate(toggles):
            cb = QCheckBox(text)
            cb.setChecked(default)
            cb.toggled.connect(lambda on, a=attr: (setattr(self.sphere, a, on), self.sphere.update()))
            vl.addWidget(cb, row + i // 2, i % 2)
        lay.addWidget(view)

        info = QGroupBox("Engine")
        il = QFormLayout(info)
        self.block_label = QLabel()
        self.latency_label = QLabel("—")
        self.dsp_label = QLabel("—")
        self.cpu_label = QLabel("—")
        self.underrun_label = QLabel("—")
        self.device_label = QLabel("—")
        self.device_label.setWordWrap(True)
        il.addRow("Output device", self.device_label)
        il.addRow("Block size", self.block_label)
        il.addRow("Output latency", self.latency_label)
        il.addRow("DSP time", self.dsp_label)
        il.addRow("Stream CPU load", self.cpu_label)
        il.addRow("Dropouts", self.underrun_label)
        lay.addWidget(info)
        lay.addStretch()
        self._speed_changed(self.speed_slider.value())
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(page)
        return scroll

    def _build_transport(self):
        bar = QWidget()
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(0, 0, 0, 0)
        self.play_btn = QPushButton(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay), "Play")
        self.play_btn.setCheckable(True)
        self.play_btn.setMinimumWidth(96)
        self.play_btn.toggled.connect(self._toggle_play)
        stop_btn = QPushButton(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaStop), "Stop")
        stop_btn.clicked.connect(self._stop)
        self.loop_check = QCheckBox("Loop")
        self.loop_check.setChecked(True)
        self.loop_check.toggled.connect(lambda on: self._set("loop", on))
        self.waveform = WaveformView()
        self.waveform.seekRequested.connect(lambda f: self._send("seek", f))
        self.time_label = QLabel("0:00 / 0:00")
        self.time_label.setMinimumWidth(90)
        self.vol_slider = QSlider(Qt.Orientation.Horizontal, minimum=-40, maximum=12, value=-6)
        self.vol_slider.setFixedWidth(120)
        self.vol_label = QLabel()
        self.vol_label.setMinimumWidth(48)
        self.vol_slider.valueChanged.connect(self._volume_changed)
        self.mute_check = QCheckBox("Mute")
        self.mute_check.toggled.connect(lambda on: self._set("muted", on))
        self.meter = LevelMeter()
        self.meter.clipReset.connect(lambda: self._send("clear_clip"))

        for w in (self.play_btn, stop_btn, self.loop_check):
            lay.addWidget(w)
        lay.addWidget(self.waveform, 1)
        for w in (self.time_label, QLabel("Volume"), self.vol_slider, self.vol_label, self.mute_check, self.meter):
            lay.addWidget(w)
        self._volume_changed(self.vol_slider.value())
        return bar

    def _build_shortcuts(self):
        def nudge(d_az, d_el):
            return lambda: self.apply_target((self.target_az + d_az) % 360,
                                             float(np.clip(self.target_el + d_el, -90, 90)))
        bindings = [
            ("Left", nudge(5, 0)), ("Right", nudge(-5, 0)), ("Up", nudge(0, 5)), ("Down", nudge(0, -5)),
            ("Shift+Left", nudge(1, 0)), ("Shift+Right", nudge(-1, 0)),
            ("Shift+Up", nudge(0, 1)), ("Shift+Down", nudge(0, -1)),
            ("Home", lambda: self.apply_target(0.0, 0.0)),
            ("Space", lambda: self.play_btn.toggle()),
            ("Return", self._game_action), ("Enter", self._game_action),
        ]
        for i, name in enumerate(SphereView.CAMERA_PRESETS):
            bindings.append((str(i + 1), lambda n=name: self.sphere.set_camera(n)))
        for keys, fn in bindings:
            QShortcut(QKeySequence(keys), self, activated=fn)

    # ----- direction control -----

    def apply_target(self, az, el):
        if self.lock_az.isChecked():
            az = self.target_az
        if self.lock_el.isChecked():
            el = self.target_el
        step = self.step_combo.currentData()
        if step:
            az, el = round(az / step) * step, round(el / step) * step
        az, el = float(az) % 360.0, float(np.clip(el, -90.0, 90.0))
        self.target_az, self.target_el = az, el

        self._set("target_az", az)
        self._set("target_el", el)
        for w, v in ((self.az_slider, int(round(az * 10)) % 3600), (self.az_spin, az),
                     (self.el_slider, int(round(el * 10))), (self.el_spin, el)):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)
        self._refresh()

    def _refresh(self):
        """Pull the audio process state into the views (runs on a timer)."""
        if self.audio:
            for event in self.audio.poll_events():
                self._handle_event(event)
        self._poll_render()
        target = (self.target_az, self.target_el)
        current, tri, weights = target, None, None
        if self.audio and self.ready and self.stream_ok:
            a = self.audio
            current = (a.get("cur_az"), a.get("cur_el"))
            tri = [int(a.get(k)) for k in ("tri0", "tri1", "tri2")]
            weights = [a.get(k) for k in ("w0", "w1", "w2")]
            duration = a.get("duration")
            self.waveform.set_progress(a.get("progress"))
            self.time_label.setText(f"{self._fmt(a.get('progress') * duration)} / {self._fmt(duration)}")
            if self.game is None:
                self.meter.set_levels(a.get("peak_L"), a.get("peak_R"), a.get("clipped") > 0)
            else:
                self.meter.set_levels(0.0, 0.0, False)  # left/right levels would give the answer away
            if self.rec_btn.isChecked() or not self.recording_saved:
                self.rec_label.setText(f"{a.get('rec_seconds'):.1f} s recorded")
            budget = 1000 * BLOCK_SIZE / self.sample_rate
            self.dsp_label.setText(f"{a.get('block_ms'):.2f} ms avg · {a.get('block_ms_max'):.1f} ms peak\n"
                                   f"per block (budget {budget:.1f} ms)")
            self.cpu_label.setText(f"{100 * a.get('cpu_load'):.1f} %")
            self.underrun_label.setText(f"{int(a.get('underruns'))} buffer underruns")
        if self.follow_check.isChecked():
            target = current  # the path drives the source, not the manual target
        if self.game is not None:
            current, tri, weights = target, None, None  # never show where the hidden sound is
        self.sphere.set_state(target, current, tri, weights)
        self.top_view.set_state(target, current)
        self.elev_view.set_state(target, current)

    @staticmethod
    def _fmt(seconds):
        return f"{int(seconds // 60)}:{int(seconds % 60):02d}"

    # ----- talking to the audio process -----

    def _engine_settings(self):
        return {
            "target_az": self.target_az, "target_el": self.target_el,
            "gain": 10 ** (self.vol_slider.value() / 20), "muted": self.mute_check.isChecked(),
            "loop": self.loop_check.isChecked(), "max_speed": self.speed_slider.value(),
            "interp_mode": INTERPOLATION_MODES.index(self._interp_mode()),
            "crossfade": self.crossfade_check.isChecked(),
        }

    def _interp_mode(self):
        return next(name for name, radio in self.mode_radios.items() if radio.isChecked())

    def _set(self, name, value):
        """Continuous control: written to shared memory, picked up by the next audio block."""
        if self.audio:
            self.audio.set(name, value)

    def _send(self, cmd, *args):
        if self.audio and self.ready:
            self.audio.send(cmd, *args)

    def _handle_event(self, event):
        kind = event[0]
        if kind == "ready":
            self._audio_ready(event[1])
        elif kind == "audio_loaded":
            name, envelope, duration = event[1:4]
            scene_path = event[4] if len(event) > 4 else None
            if (scene_path is not None and self.game is None and self.scene_radio.isChecked()
                    and name == self.scene_combo.currentText()):
                self._set_path(Trajectory.from_dict(scene_path))
                self.follow_check.setChecked(True)
            self.signal_name = name
            self.waveform.set_envelope(envelope)
            self.setWindowTitle(f"Spatial Audio Demonstration System — {name}")
            self.statusBar().showMessage(f"Loaded {name} ({self._fmt(duration)})", 4000)
        elif kind == "ended":
            self.play_btn.setChecked(False)
        elif kind == "saved":
            self.statusBar().showMessage(f"Saved {event[1]}", 6000)
        elif kind in ("error", "fatal"):
            self.statusBar().showMessage(event[1], 10000)
            if kind == "fatal":
                self.sofa_name.setText("Failed to load")
                self.audio.close()
                self.audio = None
            QMessageBox.warning(self, "Audio engine", event[1])

    # ----- loading -----

    def load_sofa(self, path):
        if self.audio:
            self.audio.close()
        self.ready = False
        self.play_btn.blockSignals(True)
        self.play_btn.setChecked(False)
        self._toggle_play_look(False)
        self.play_btn.blockSignals(False)
        self.sofa_path = Path(path)
        self.sofa_name.setText(f"Loading {self.sofa_path.name}…")
        self.statusBar().showMessage(f"Starting the audio engine: loading {self.sofa_path.name} "
                                     f"and preparing the HRTF filters…")
        self.audio = AudioProcess(path, BLOCK_SIZE, self._engine_settings(), self.device_combo.currentData())

    def _device_chosen(self, *_):
        # The stream lives in the audio process: restart it on the new device
        if self.sofa_path:
            self.load_sofa(self.sofa_path)

    def _audio_ready(self, info):
        self.ready = True
        self.sample_rate = info["sample_rate"]
        self.stream_ok = info["error"] is None
        self.sphere.set_measurements(info["az"], info["el"], info["triangles"])
        text = f"{self.sofa_path.name} · {len(info['az'])} directions · {len(info['triangles'])} triangles"
        self.sofa_name.setText(text)
        self.sofa_label.setText(f"{text} · {self.sample_rate} Hz")
        self.block_label.setText(f"{BLOCK_SIZE} samples ({1000 * BLOCK_SIZE / self.sample_rate:.1f} ms)")
        if self.stream_ok:
            self.device_label.setText(info["device"])
            self.latency_label.setText(f"{info['latency_ms']:.1f} ms "
                                       f"(+ {1000 * BLOCK_SIZE / self.sample_rate:.1f} ms block)")
            self.statusBar().showMessage("Ready.", 4000)
        else:
            self.latency_label.setText("no audio device")
            QMessageBox.warning(self, "Audio output", f"Could not open the sound card:\n{info['error']}")
        self._select_source()
        self._send_path()

    def _populate_songs(self):
        if INPUT_DIR.is_dir():
            for path in sorted(INPUT_DIR.iterdir()):
                if path.suffix.lower() in AUDIO_EXTENSIONS:
                    self.song_combo.addItem(path.name, str(path))

    def _browse_song(self):
        exts = " ".join(f"*{e}" for e in sorted(AUDIO_EXTENSIONS))
        path, _ = QFileDialog.getOpenFileName(self, "Open audio file", str(INPUT_DIR), f"Audio ({exts})")
        if path:
            index = self.song_combo.findData(path)
            if index < 0:
                self.song_combo.addItem(Path(path).name, path)
                index = self.song_combo.count() - 1
            self.song_combo.setCurrentIndex(index)
            if self.song_radio.isChecked():
                self._select_source()
            else:
                self.song_radio.setChecked(True)  # toggled -> _select_source

    def _browse_sofa(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open SOFA file", str(DEFAULT_SOFA.parent), "SOFA (*.sofa)")
        if path:
            self.load_sofa(path)

    def _test_signal_chosen(self, *_):
        if self.test_radio.isChecked():
            self._select_source()
        else:
            self.test_radio.setChecked(True)  # toggled -> _select_source

    def _scene_chosen(self, *_):
        if self.scene_radio.isChecked():
            self._select_source()
        else:
            self.scene_radio.setChecked(True)  # toggled -> _select_source

    def _select_source(self):
        if not (self.audio and self.ready):
            return
        if self.scene_radio.isChecked():
            self.statusBar().showMessage(f"Building the scene: {self.scene_combo.currentText()}…")
            self._send("scene", self.scene_combo.currentText())
            return
        if self.path is not None and self.path.name in SCENES and self.follow_check.isChecked():
            self.follow_check.setChecked(False)  # a scene's motion does not belong to other sounds
        if self.test_radio.isChecked():
            self._send("test", self.test_combo.currentText())
            return
        path = self.song_combo.currentData()
        if path:
            self.statusBar().showMessage(f"Decoding {Path(path).name}…")
            self._send("audio", path)

    # ----- transport & recording -----

    def _toggle_play(self, playing):
        self._toggle_play_look(playing)
        self._send("play", playing)

    def _toggle_play_look(self, playing):
        icon = QStyle.StandardPixmap.SP_MediaPause if playing else QStyle.StandardPixmap.SP_MediaPlay
        self.play_btn.setIcon(self.style().standardIcon(icon))
        self.play_btn.setText("Pause" if playing else "Play")

    def _stop(self):
        self.play_btn.setChecked(False)
        self._send("stop")

    def _volume_changed(self, db):
        self.vol_label.setText(f"{db:+d} dB")
        self._set("gain", 10 ** (db / 20))

    def _speed_changed(self, value):
        self.speed_label.setText("instant" if value == 0 else f"{value}°/s")
        self._set("max_speed", value)

    def _recorded_seconds(self):
        return self.audio.get("rec_seconds") if self.audio and self.ready else 0.0

    def _toggle_recording(self, on):
        if not (self.audio and self.ready):
            self.rec_btn.setChecked(False)
            return
        self._send("record", on)
        if on:
            self.recording_saved = False
            self.rec_btn.setText("■ Stop recording")
            self.rec_btn.setStyleSheet("background: #b3261e; color: white;")
            if not self.play_btn.isChecked():
                self.play_btn.setChecked(True)
        else:
            self.rec_btn.setText("● Record")
            self.rec_btn.setStyleSheet("")

    def _save_recording(self):
        if self._recorded_seconds() == 0:
            QMessageBox.information(self, "Recording", "Nothing has been recorded yet.")
            return False
        self.rec_btn.setChecked(False)
        default = OUTPUT_DIR / f"{self.signal_name or 'session'}_gui_session.wav"
        path, _ = QFileDialog.getSaveFileName(self, "Save recording", str(default), "WAV (*.wav)")
        if not path:
            return False
        self._send("save", path)
        event = self.audio.wait_for({"saved", "error"}, timeout=60)
        if event is None or event[0] != "saved":
            QMessageBox.warning(self, "Recording", event[1] if event else "Saving timed out.")
            return False
        self.recording_saved = True
        self.statusBar().showMessage(f"Saved {path}", 6000)
        return True

    # ----- paths -----

    def _set_path(self, path):
        path.loop = self.path_loop_check.isChecked()
        self.path = path
        points = path.sample(400)
        self.sphere.set_path(points, path.name)
        self.top_view.set_path(*angles_of(points))
        self.path_label.setText(f"<b>{path.name}</b> · {path.duration:.1f} s · {len(path.times)} points")
        self._send_path()

    def _send_path(self):
        following = self.follow_check.isChecked() and self.path is not None
        self.sphere.following = following
        self._send("path", self.path.to_dict() if following else None)

    def _follow_toggled(self, on):
        if on and self.path is None:
            QMessageBox.information(self, "Path", "Create, record or load a path first.")
            self.follow_check.setChecked(False)
            return
        # When following stops, the source glides from where it is back to the manual target
        self._send_path()

    def _path_loop_changed(self, on):
        if self.path is not None:
            self.path.loop = on
            self._send_path()

    def _preset_fields_enabled(self, name):
        used = PRESETS[name]
        for key, widget in self._preset_fields.items():
            widget.setEnabled(key in used)

    def _create_preset(self):
        self._set_path(make_preset(
            self.preset_combo.currentText(), start_az=self.preset_start.value(),
            elevation=self.preset_el.value(), speed=self.preset_speed.value(),
            direction=self.preset_dir.currentData(), height=self.preset_height.value()))

    def _toggle_gesture(self, on):
        if on:
            self.follow_check.setChecked(False)
            self._gesture = []
            self._gesture_t0 = time.perf_counter()
            self.gesture_timer.start()
            self.gesture_btn.setText("■ Stop recording")
            self.gesture_btn.setStyleSheet("background: #b3261e; color: white;")
            return
        self.gesture_timer.stop()
        self.gesture_btn.setText("● Record gesture")
        self.gesture_btn.setStyleSheet("")
        g = np.array(self._gesture) if self._gesture else np.zeros((0, 3))
        # Trim the still parts before the first and after the last movement
        moving = np.flatnonzero(np.any(np.abs(np.diff(g[:, 1:], axis=0)) > 1e-6, axis=1)) if len(g) > 1 else []
        if len(moving) == 0:
            self.gesture_label.setText("Nothing moved. Press record and move the source.")
            return
        g = g[moving[0]:moving[-1] + 2]
        self._set_path(Trajectory.from_angles(g[:, 0], g[:, 1], g[:, 2], name="Recorded gesture"))
        self.gesture_label.setText(f"Recorded {g[-1, 0] - g[0, 0]:.1f} s of motion.")

    def _sample_gesture(self):
        t = time.perf_counter() - self._gesture_t0
        self._gesture.append((t, self.target_az, self.target_el))
        self.gesture_label.setText(f"Recording… {t:.1f} s")

    def _refresh_keyframe_list(self):
        self.key_list.clear()
        for t, az, el in self.keyframes:
            self.key_list.addItem(f"{t:6.1f} s     az {az:6.1f}°     el {el:+5.1f}°")

    def _add_keyframe(self):
        t = self.key_time.value()
        self.keyframes = sorted([k for k in self.keyframes if abs(k[0] - t) > 1e-6]
                                + [(t, self.target_az, self.target_el)])
        self._refresh_keyframe_list()
        self.key_time.setValue(t + 2.0)

    def _keyframe_clicked(self, item):
        t, az, el = self.keyframes[self.key_list.row(item)]
        self.apply_target(az, el)

    def _remove_keyframe(self):
        row = self.key_list.currentRow()
        if row >= 0:
            del self.keyframes[row]
            self._refresh_keyframe_list()

    def _clear_keyframes(self):
        self.keyframes = []
        self._refresh_keyframe_list()
        self.key_time.setValue(0.0)

    def _path_from_keyframes(self):
        if len(self.keyframes) < 2:
            QMessageBox.information(self, "Keyframes", "Add at least two keyframes at different times.")
            return
        t, az, el = np.array(self.keyframes).T
        self._set_path(Trajectory.from_angles(t, az, el, name="Keyframes"))

    @staticmethod
    def _slug(text):
        return re.sub(r"[^0-9A-Za-z]+", "_", text).strip("_").lower() or "path"

    def _save_path(self):
        if self.path is None:
            QMessageBox.information(self, "Path", "There is no path to save yet.")
            return
        default = OUTPUT_DIR / f"{self._slug(self.path.name)}.json"
        path, _ = QFileDialog.getSaveFileName(self, "Save path", str(default), "Path (*.json)")
        if path:
            self.path.save(path)
            self.statusBar().showMessage(f"Saved path to {path}", 6000)

    def _load_path(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load path", str(OUTPUT_DIR), "Path (*.json)")
        if not path:
            return
        try:
            loaded = Trajectory.load(path)
        except Exception as exc:
            QMessageBox.warning(self, "Load path", f"Could not read {Path(path).name}:\n{exc}")
            return
        self.path_loop_check.blockSignals(True)
        self.path_loop_check.setChecked(loaded.loop)
        self.path_loop_check.blockSignals(False)
        self._set_path(loaded)

    def _render_path(self):
        if self.path is None:
            QMessageBox.information(self, "Render", "Create, record or load a path first.")
            return
        if self.sofa_path is None:
            return
        if self.scene_radio.isChecked():
            source, stem = ("scene", self.scene_combo.currentText()), self.scene_combo.currentText()
        elif self.test_radio.isChecked():
            source, stem = ("test", self.test_combo.currentText()), self.test_combo.currentText()
        else:
            song = self.song_combo.currentData()
            if not song:
                QMessageBox.information(self, "Render", "Choose an input signal in the Audio tab.")
                return
            source, stem = ("audio", song), Path(song).stem
        default = OUTPUT_DIR / f"{self._slug(stem)}_{self._slug(self.path.name)}.wav"
        out, _ = QFileDialog.getSaveFileName(self, "Render to WAV", str(default), "WAV (*.wav)")
        if not out:
            return
        options = {"mode": self._interp_mode(), "crossfade": self.crossfade_check.isChecked()}
        self.render_job = RenderJob(self.sofa_path, source, self.path.to_dict(), out, BLOCK_SIZE, options)
        self.render_btn.setEnabled(False)
        self.render_progress.setValue(0)
        self.render_label.setText("Starting…")

    def _poll_render(self):
        job = self.render_job
        if job is None:
            return
        events = job.poll_events()
        for event in events:
            if event[0] == "progress":
                self.render_progress.setValue(int(event[1] * 1000))
                self.render_label.setText(event[2])
            elif event[0] == "done":
                self.render_progress.setValue(1000)
                self.render_label.setText(f"Saved {Path(event[1]).name} ({self._fmt(event[2])})")
                self.statusBar().showMessage(f"Rendered {event[1]}", 8000)
                self.render_job = None
            elif event[0] == "error":
                self.render_label.setText(event[1])
                QMessageBox.warning(self, "Render", event[1])
                self.render_job = None
        if self.render_job is not None and not events and not job.process.is_alive():
            self.render_label.setText("The render process stopped unexpectedly.")
            self.render_job = None
        self.render_btn.setEnabled(self.render_job is None)

    # ----- localization game -----

    def _start_or_quit_game(self):
        if self.game is None:
            self._start_game()
        else:
            self._end_game()
            self.game_status.setText("Game stopped. Press Start to play again.")

    def _start_game(self):
        if not (self.audio and self.ready and self.stream_ok):
            QMessageBox.information(self, "Game", "The audio engine is not ready yet.")
            return
        self._game_restore = {
            "follow": self.follow_check.isChecked(), "lock_az": self.lock_az.isChecked(),
            "lock_el": self.lock_el.isChecked(), "step": self.step_combo.currentIndex(),
            "loop": self.loop_check.isChecked(), "target": (self.target_az, self.target_el),
        }
        self.follow_check.setChecked(False)
        self.lock_az.setChecked(False)
        self.step_combo.setCurrentIndex(0)
        self.loop_check.setChecked(True)
        self.game = LocalizationGame(self.game_difficulty.currentText())
        for w in (self.game_difficulty, self.game_sound):
            w.setEnabled(False)
        self.game_start_btn.setText("Quit game")
        self.game_action_btn.setEnabled(True)
        self.top_view.guess_mode = self.elev_view.guess_mode = True
        self.last_game_list.clear()
        self._send("test", self.game_sound.currentText())
        self._game_round_start()

    def _game_round_start(self):
        self.game_phase = "guess"
        self._send("fixed", self.game.current_target)
        self._send("seek", 0.0)
        ear_level = DIFFICULTIES[self.game.difficulty] == (0.0, 0.0)
        self.lock_el.setChecked(False)
        self.apply_target(0.0, 0.0)
        self.lock_el.setChecked(ear_level)  # easy: the marker only moves around the head
        self.play_btn.setChecked(True)
        self.game_status.setText(f"Sound {self.game.round_number} of {ROUNDS}: where is it coming from?")
        self.game_action_btn.setText("Confirm guess (Enter)")
        self.game_result.setText("")
        self.game_score.setText(f"Score {self.game.total} / {ROUNDS * MAX_POINTS}")
        self._set_game_view(None, None)

    def _set_game_view(self, truth, result):
        number = len(self.game.results) if truth is not None else self.game.round_number
        self.sphere.game = {"title": f"Sound {number} of {ROUNDS}",
                            "truth": None if truth is None else direction_vector(*truth), "result": result}
        self.top_view.answer = self.elev_view.answer = truth
        self.sphere.update()
        self._refresh()

    def _game_action(self):
        if self.game is None:
            return
        if self.game_phase == "guess":
            r = self.game.submit(self.target_az, self.target_el)
            self.game_phase = "reveal"
            mixup = "  ·  front/back mix-up" if r.front_back else ""
            result = f"Off by {r.error:.0f}°  →  {r.points} points{mixup}"
            self.game_result.setText(f"<b>{result}</b><br>The sound was at az {r.truth_az:.0f}°, "
                                     f"el {r.truth_el:+.0f}°. It keeps playing from there.")
            self.game_score.setText(f"Score {self.game.total} / {ROUNDS * MAX_POINTS}")
            self.game_status.setText(f"Sound {len(self.game.results)} of {ROUNDS}: here it was.")
            self.last_game_list.addItem(
                f"{len(self.game.results)}.  {r.error:5.1f}°   {r.points:4d} pts   "
                f"(sound az {r.truth_az:5.1f}°  el {r.truth_el:+5.1f}°){'   F/B' if r.front_back else ''}")
            self.game_action_btn.setText("See results (Enter)" if self.game.finished else "Next sound (Enter)")
            self._set_game_view((r.truth_az, r.truth_el), result)
        elif self.game.finished:
            self._finish_game()
        else:
            self._game_round_start()

    def _finish_game(self):
        game = self.game
        rank, new_best = self.scorebook.record(game, self.game_sound.currentText())
        self._end_game()
        summary = f"Final score {game.total} / {ROUNDS * MAX_POINTS}  ·  mean error {game.mean_error:.0f}°"
        mixups = sum(r.front_back for r in game.results)
        if mixups:
            summary += f"  ·  {mixups} front/back mix-up{'s' if mixups > 1 else ''}"
        if new_best:
            summary = "New high score!  " + summary
        elif rank:
            summary += f"  ·  #{rank} in the high scores"
        self.game_status.setText(summary)
        self.statusBar().showMessage(summary, 10000)
        self._show_records()

    def _end_game(self):
        """Leave game mode and give the controls back as they were."""
        self.game = None
        self.game_phase = None
        self._send("fixed", None)
        self.play_btn.setChecked(False)
        self.sphere.game = None
        self.sphere.trail.clear()
        self.top_view.answer = self.elev_view.answer = None
        self.top_view.guess_mode = self.elev_view.guess_mode = False
        restore = self._game_restore or {}
        self.lock_az.setChecked(False)
        self.lock_el.setChecked(False)
        self.apply_target(*restore.get("target", (0.0, 0.0)))
        self.lock_az.setChecked(restore.get("lock_az", False))
        self.lock_el.setChecked(restore.get("lock_el", False))
        self.step_combo.setCurrentIndex(restore.get("step", 0))
        self.loop_check.setChecked(restore.get("loop", True))
        self.follow_check.setChecked(restore.get("follow", False))
        self._select_source()  # back to the input chosen in the Audio tab
        for w in (self.game_difficulty, self.game_sound):
            w.setEnabled(True)
        self.game_start_btn.setText("Start game")
        self.game_action_btn.setEnabled(False)
        self.game_action_btn.setText("Confirm guess")
        self._refresh()

    def _show_records(self, *_):
        difficulty = self.game_difficulty.currentText()
        best = self.scorebook.best(difficulty)
        self.best_label.setText(f"<b>Best: {best} / {ROUNDS * MAX_POINTS}</b>  ({difficulty})" if best
                                else f"No games yet at {difficulty}.")
        self.records_list.clear()
        for i, entry in enumerate(self.scorebook.high_scores(difficulty), start=1):
            self.records_list.addItem(f"{i:2d}.  {entry['score']:5d}    mean error {entry['mean_error']:5.1f}°"
                                      f"    {entry['date']}")

    def _export_results(self):
        if not self.scorebook.data["history"]:
            QMessageBox.information(self, "Export", "No games have been played yet.")
            return
        default = OUTPUT_DIR / "localization_results.csv"
        path, _ = QFileDialog.getSaveFileName(self, "Export results", str(default), "CSV (*.csv)")
        if path:
            rows = self.scorebook.export_csv(path)
            self.statusBar().showMessage(f"Exported {rows} guesses to {path}", 8000)

    def _reset_records(self):
        answer = QMessageBox.question(self, "Reset high scores",
                                      "Delete all high scores? (The results history is kept.)")
        if answer == QMessageBox.StandardButton.Yes:
            self.scorebook.reset_high_scores()
            self._show_records()

    def closeEvent(self, event):
        if not self.recording_saved and self._recorded_seconds() > 0:
            answer = QMessageBox.question(
                self, "Unsaved recording", "Save the recorded session before quitting?",
                QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel)
            if answer == QMessageBox.StandardButton.Cancel:
                event.ignore()
                return
            if answer == QMessageBox.StandardButton.Save and not self._save_recording():
                event.ignore()
                return
        if self.render_job:
            self.render_job.cancel()
        if self.audio:
            self.audio.close()
        event.accept()


def apply_dark_theme(app):
    app.setStyle("Fusion")
    pal = QPalette()
    roles = {
        QPalette.ColorRole.Window: PANEL, QPalette.ColorRole.WindowText: TEXT,
        QPalette.ColorRole.Base: BG, QPalette.ColorRole.AlternateBase: PANEL,
        QPalette.ColorRole.Text: TEXT, QPalette.ColorRole.Button: QColor("#2d3039"),
        QPalette.ColorRole.ButtonText: TEXT, QPalette.ColorRole.Highlight: SOURCE.darker(115),
        QPalette.ColorRole.HighlightedText: QColor("white"), QPalette.ColorRole.ToolTipBase: PANEL,
        QPalette.ColorRole.ToolTipText: TEXT,
    }
    for role, color in roles.items():
        pal.setColor(role, color)
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, MUTED.darker(130))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, MUTED.darker(130))
    app.setPalette(pal)
    app.setStyleSheet("QGroupBox { font-weight: 600; margin-top: 10px; padding-top: 6px; }"
                      "QGroupBox::title { subcontrol-origin: margin; left: 8px; }")


def main():
    app = QApplication(sys.argv)
    apply_dark_theme(app)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    main()
