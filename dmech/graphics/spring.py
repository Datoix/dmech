from typing import Any, List, Tuple

import numpy as np

from dmech import models
from dmech.graphics.base import AnimationView, Trail, positions, segment_lengths
from dmech.system import System


class SpringView(AnimationView):
    def __init__(self, model: models.SpringModel, solution: Any, system: System):
        super().__init__(model, solution, system)
        self._energy_drift, self._e0 = self._energy_drift_series()

    @staticmethod
    def _coil_path(ax_: float, ay_: float, bx_: float, by_: float) -> Tuple[np.ndarray, np.ndarray]:
        tang = np.array([bx_ - ax_, by_ - ay_])
        leng = np.linalg.norm(tang) + 1e-10
        unit_t = tang / leng
        unit_n = np.array([-unit_t[1], unit_t[0]])
        pts = []
        for i, t in enumerate(np.linspace(0.0, 1.0, 22)):
            base = np.array([ax_, ay_]) + t * tang
            if 0 < i < 21:
                base = base + (1 if i % 2 else -1) * 0.09 * unit_n
            pts.append(base)
        pts = np.array(pts)
        return pts[:, 0], pts[:, 1]

    def _energy_drift_series(self) -> Tuple[np.ndarray, float]:
        model = self.model
        n = self.n_coords
        pos = self.solution.y[:n]
        vel = self.solution.y[n:]
        masses = np.array([m for entity in self.system.entities for m in entity.mass])
        ke = 0.5 * np.sum(masses[:, None] * vel**2, axis=0)
        pe_grav = (
            masses[1] * model.gravity * pos[1]
            + masses[3] * model.gravity * pos[3]
            + masses[5] * model.gravity * pos[5]
        )
        xs, ys = pos[0::2], pos[1::2]
        pe_spring = np.zeros(pos.shape[1])
        for i in range(len(xs) - 1):
            dist = np.hypot(xs[i + 1] - xs[i], ys[i + 1] - ys[i])
            pe_spring += 0.5 * model.spring_k * (dist - model.rest_length) ** 2
        energy = ke + pe_grav + pe_spring
        return np.abs(energy - energy[0]), float(energy[0])

    def setup(self, ax) -> None:
        model = self.model
        self._setup_axes(ax)
        self._setup_info_text(ax)
        self.links = [
            ax.plot([], [], "-", lw=2.0, color=c, zorder=3)[0]
            for c in model.bob_colors
        ]
        n_points = self.n_coords // 2
        self.bobs = [
            ax.plot(
                [], [], "o", markersize=12,
                color=model.bob_colors[i % len(model.bob_colors)], zorder=4,
            )[0]
            for i in range(n_points - 1)
        ]
        self.trail = Trail(ax, model.trail_length)
        self._artists = [*self.links, *self.bobs]

    def update(self, frame: int) -> List[Any]:
        state = self.solution.y[:, frame]
        xs, ys = positions(state, self.n_coords)
        for i, link in enumerate(self.links):
            link.set_data(*self._coil_path(xs[i], ys[i], xs[i + 1], ys[i + 1]))
        for i, bob in enumerate(self.bobs):
            bob.set_data([xs[i + 1]], [ys[i + 1]])
        self.trail.track(xs[-1], ys[-1])

        model = self.model
        lengths = segment_lengths(xs, ys)
        labels = "   ".join(f"L{i + 1}={lengths[i]:.3f} m" for i in range(len(lengths)))
        self._info_text.set_text(
            f"{labels}   (rest {model.rest_length:.2f})\n"
            f"ΔE = {self._energy_drift[frame]:.2e} J  (E₀={self._e0:.2f})",
        )
        return [*self._blit_artists(), self.trail.line]
