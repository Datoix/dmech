from typing import Any, List

import numpy as np

from dmech import models
from dmech.graphics.base import AnimationView, Trail, positions, segment_lengths
from dmech.system import System


class RodView(AnimationView):
    def __init__(self, model: models.RodModel, solution: Any, system: System | None = None):
        super().__init__(model, solution, system)
        self._constraint_drift = self._rod_length_errors()

    def _rod_length_errors(self) -> np.ndarray:
        pos = self.solution.y[: self.n_coords]
        errors = []
        for i, length in enumerate(self.model.rod_lengths):
            x1, y1 = pos[i * 2], pos[i * 2 + 1]
            x2, y2 = pos[i * 2 + 2], pos[i * 2 + 3]
            errors.append(np.abs(np.hypot(x2 - x1, y2 - y1) - length))
        return np.max(errors, axis=0)

    def setup(self, ax) -> None:
        model = self.model
        self._setup_axes(ax)
        self._setup_info_text(ax)
        self.links = [
            ax.plot([], [], "o-", lw=2.5, color=model.rod_color, markersize=10, zorder=3)[0]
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
        self.links[0].set_data(xs, ys)
        for i, bob in enumerate(self.bobs):
            bob.set_data([xs[i + 1]], [ys[i + 1]])
        self.trail.track(xs[-1], ys[-1])

        lengths = segment_lengths(xs, ys)
        model = self.model
        drift = self._constraint_drift[frame]
        if len(model.rod_lengths) == 1:
            self._info_text.set_text(
                f"L={lengths[0]:.3f} m  (target {model.rod_lengths[0]:.2f})\n"
                f"|C|_max = {drift:.2e} m",
            )
        else:
            labels = "  ".join(f"L{i + 1}={lengths[i]:.3f}" for i in range(len(lengths)))
            targets = ", ".join(f"{t:.2f}" for t in model.rod_lengths)
            self._info_text.set_text(
                f"{labels}  (targets {targets})\n|C|_max = {drift:.2e} m",
            )
        return [*self._blit_artists(), self.trail.line]
