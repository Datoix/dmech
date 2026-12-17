"""Shared 2-D outline helpers for gear/rack/hand drawings."""

from typing import List, Sequence, Tuple

import numpy as np


def gear_outline(
    cx: float, cy: float, radius: float, angle: float, n_teeth: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    angles = np.linspace(0.0, 2.0 * np.pi, n_teeth * 2 + 1) + angle
    radii = np.array([radius * (1.12 if i % 2 else 1.0) for i in range(len(angles))])
    return cx + radii * np.cos(angles), cy + radii * np.sin(angles)


def rack_outline(
    x: float, y: float, length: float, height: float, n_teeth: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    half = length / 2.0
    tooth_w = length / n_teeth
    pts: List[Tuple[float, float]] = []
    x0 = x - half
    for i in range(n_teeth):
        xi = x0 + i * tooth_w
        pts.append((xi, y - height / 2))
        pts.append((xi + tooth_w * 0.5, y - height / 2))
        pts.append((xi + tooth_w * 0.5, y + height / 2))
        pts.append((xi + tooth_w, y + height / 2))
    pts.append((x0 + length, y - height / 2))
    arr = np.array(pts)
    return arr[:, 0], arr[:, 1]


def rotate_points(
    origin: Tuple[float, float],
    angle: float,
    points: Sequence[Tuple[float, float]],
    *,
    mirror_y: bool = False,
) -> Tuple[List[float], List[float]]:
    """Rigidly place local (x, y) points at origin with orientation angle."""
    c, s = np.cos(angle), np.sin(angle)
    ox, oy = origin
    xs, ys = [], []
    for x, y in points:
        if mirror_y:
            y = -y
        xs.append(ox + c * x - s * y)
        ys.append(oy + s * x + c * y)
    return xs, ys


def oriented_box(
    cx: float, cy: float, length: float, width: float, angle: float,
) -> Tuple[List[float], List[float]]:
    c, s = np.cos(angle), np.sin(angle)
    hx, hy = length / 2.0, width / 2.0
    corners = ((hx, hy), (hx, -hy), (-hx, -hy), (-hx, hy), (hx, hy))
    xs = [cx + c * px - s * py for px, py in corners]
    ys = [cy + s * px + c * py for px, py in corners]
    return xs, ys
