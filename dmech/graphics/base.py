from abc import ABC, abstractmethod
from typing import Any, List, Sequence, Tuple

import jax.numpy as jnp
import numpy as np

from dmech import models
from dmech.system import System


def positions(state: np.ndarray, n_coords: int) -> Tuple[List[float], List[float]]:
    """Interleave even/odd DOFs into (x list, y list) for planar point chains."""
    xs = [float(state[i]) for i in range(0, n_coords, 2)]
    ys = [float(state[i]) for i in range(1, n_coords, 2)]
    return xs, ys


def segment_lengths(xs: Sequence[float], ys: Sequence[float]) -> List[float]:
    return [float(np.hypot(xs[i + 1] - xs[i], ys[i + 1] - ys[i])) for i in range(len(xs) - 1)]


def constraint_drift_series(system: System, solution: Any, n_coords: int) -> np.ndarray:
    """Per-frame max |C(q)| for HUD overlays."""
    drifts = []
    for frame in range(solution.y.shape[1]):
        q = jnp.array(solution.y[:n_coords, frame], dtype=jnp.float64)
        c = system._global_constraints(q)
        drifts.append(float(np.max(np.abs(np.array(c)))))
    return np.array(drifts)


class Trail:
    def __init__(self, ax, max_length: int):
        self._xs: List[float] = []
        self._ys: List[float] = []
        self._max = max_length
        self.line, = ax.plot([], [], "-", lw=0.9, color="steelblue", alpha=0.45)

    def track(self, x: float, y: float):
        self._xs.append(x)
        self._ys.append(y)
        if len(self._xs) > self._max:
            self._xs.pop(0)
            self._ys.pop(0)
        self.line.set_data(self._xs, self._ys)


class AnimationView(ABC):
    def __init__(self, model: models.ModelBase, solution: Any, system: System | None = None):
        self.model = model
        self.solution = solution
        self.system = system
        self.n_coords = len(solution.y) // 2
        self._info_text = None
        self._artists: List[Any] = []

    @property
    def fps(self) -> int:
        return self.model.fps

    @property
    def figsize(self) -> Tuple[float, float]:
        return self.model.figsize

    def _setup_axes(self, ax) -> None:
        r = self.model.view_radius
        ax.set_xlim(-r, r)
        ax.set_ylim(-r - 0.2, self.model.y_top)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.4)
        ax.set_title(self.model.title)
        ax.plot(0, 0, "ks", markersize=10, zorder=5)

    def _setup_info_text(self, ax) -> None:
        self._info_text = ax.text(
            0.02, 0.97, "", transform=ax.transAxes,
            fontsize=8, va="top", family="monospace", color="#444",
        )

    @abstractmethod
    def setup(self, ax) -> None:
        ...

    @abstractmethod
    def update(self, frame: int) -> List[Any]:
        ...

    def _blit_artists(self) -> List[Any]:
        return [*self._artists, self._info_text]
