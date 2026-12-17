from typing import Any, List

from dmech import models
from dmech.graphics.base import AnimationView, constraint_drift_series
from dmech.graphics.shapes import gear_outline
from dmech.system import System


class GearView(AnimationView):
    def __init__(self, model: models.GearModel, solution: Any, system: System):
        super().__init__(model, solution, system)
        self._constraint_drift = constraint_drift_series(system, solution, self.n_coords)

    def setup(self, ax) -> None:
        model = self.model
        r = model.view_radius
        ax.set_xlim(-r, r)
        ax.set_ylim(-r, r)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.4)
        ax.set_title(model.title)
        self._setup_info_text(ax)

        self.gear_artists = [
            ax.plot(
                [], [], "-", lw=1.5,
                color=model.gear_colors[i % len(model.gear_colors)], zorder=3,
            )[0]
            for i in range(len(model.gear_centers))
        ]
        self.center_markers = [
            ax.plot([], [], "+", markersize=8, color="#333", zorder=4)[0]
            for _ in model.gear_centers
        ]
        self._artists = [*self.gear_artists, *self.center_markers]

    def update(self, frame: int) -> List[Any]:
        model = self.model
        state = self.solution.y[:, frame]
        for i, (cx, cy) in enumerate(model.gear_centers):
            angle = float(state[model.angle_indices[i]])
            self.gear_artists[i].set_data(*gear_outline(cx, cy, model.gear_radii[i], angle))
            self.center_markers[i].set_data([cx], [cy])

        drift = self._constraint_drift[frame]
        lines = [f"|C|_max = {drift:.2e}"]
        n = self.n_coords
        vel = self.solution.y[n:, frame]
        if len(model.angle_indices) >= 2:
            w1 = float(vel[model.angle_indices[0]])
            w2 = float(vel[model.angle_indices[1]])
            if abs(w1) > 1e-6:
                lines.append(f"ω₂/ω₁ = {w2 / w1:.3f}")
        self._info_text.set_text("\n".join(lines))
        return self._blit_artists()
