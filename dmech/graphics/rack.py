from typing import Any, List

from dmech import models
from dmech.graphics.base import AnimationView, constraint_drift_series
from dmech.graphics.shapes import gear_outline, rack_outline
from dmech.system import System


class RackPinionView(AnimationView):
    def __init__(self, model: models.RackPinionModel, solution: Any, system: System):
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

        self.pinion_artist = ax.plot([], [], "-", lw=1.5, color=model.pinion_color, zorder=3)[0]
        self.pinion_center_marker = ax.plot([], [], "+", markersize=8, color="#333", zorder=4)[0]
        self.rack_artist = ax.plot([], [], "-", lw=2.0, color=model.rack_color, zorder=2)[0]
        self._artists = [self.pinion_artist, self.pinion_center_marker, self.rack_artist]

    def update(self, frame: int) -> List[Any]:
        model = self.model
        assert model.rack is not None
        state = self.solution.y[:, frame]
        cx, cy = model.pinion_center
        angle = float(state[model.angle_index])
        self.pinion_artist.set_data(*gear_outline(cx, cy, model.pinion_radius, angle))
        self.pinion_center_marker.set_data([cx], [cy])
        rack_x = float(state[model.rack.x_index])
        self.rack_artist.set_data(
            *rack_outline(rack_x, model.rack.y, model.rack.length, model.rack.height),
        )

        n = self.n_coords
        vel = self.solution.y[n:, frame]
        x_dot = float(vel[model.rack.x_index])
        theta_dot = float(vel[model.angle_index])
        self._info_text.set_text(
            f"|C|_max = {self._constraint_drift[frame]:.2e}\n"
            f"ẋ = {x_dot:.3f}   θ̇ = {theta_dot:.3f}",
        )
        return self._blit_artists()
