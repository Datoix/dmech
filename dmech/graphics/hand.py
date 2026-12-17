from typing import Any, List, Tuple

import numpy as np

from dmech import models
from dmech.graphics.base import AnimationView, constraint_drift_series
from dmech.graphics.shapes import gear_outline, oriented_box, rack_outline, rotate_points
from dmech.system import System


def _finger_angle(pin: Tuple[float, float], pivot: Tuple[float, float]) -> float:
    """World angle of the tip half of the finger (from pivot through tip)."""
    return float(np.arctan2(pin[1] - pivot[1], pin[0] - pivot[0]) + np.pi)


def _wrap_degrees(angle: float) -> float:
    return (float(np.degrees(angle)) + 180.0) % 360.0 - 180.0


def _draw_ground_pivot(ax, x: float, y: float, outward: float) -> None:
    """Hatched ground triangle on the outward side of a fixed pivot."""
    apex_y = y + outward * 0.003
    base_y = y + outward * 0.013
    ax.fill([x, x - 0.008, x + 0.008], [apex_y, base_y, base_y], color="#222", zorder=2)
    ax.plot(x, y, "o", ms=4.5, color="#222", zorder=5)
    for i in range(4):
        x0 = x - 0.008 + i * 0.005
        ax.plot([x0, x0 + 0.004], [base_y, base_y + outward * 0.004], color="#222", lw=0.7, zorder=2)


class HandView(AnimationView):
    _block_length = 0.016
    _block_width = 0.009

    def __init__(self, model: models.HandModel, solution: Any, system: System):
        super().__init__(model, solution, system)
        self._constraint_drift = constraint_drift_series(system, solution, self.n_coords)

    def setup(self, ax) -> None:
        model = self.model
        ax.set_xlim(*model.frame.xlim)
        ax.set_ylim(*model.frame.ylim)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.35)
        ax.set_title(model.title)
        self._setup_info_text(ax)

        workpiece = model.workpiece
        angles = np.linspace(0.0, 2.0 * np.pi, 96)
        ax.plot(
            workpiece.center[0] + workpiece.radius * np.cos(angles),
            workpiece.center[1] + workpiece.radius * np.sin(angles),
            "--", color="#7aa2d4", lw=1.0, zorder=1,
        )
        _draw_ground_pivot(ax, model.pivots.upper[0], model.pivots.upper[1], 1.0)
        _draw_ground_pivot(ax, model.pivots.lower[0], model.pivots.lower[1], -1.0)

        self.pinion_artist = ax.plot([], [], "-", lw=1.4, color="#534ab7", zorder=3)[0]
        self.rack_artist = ax.plot([], [], "-", lw=1.6, color="#888480", zorder=2)[0]
        self.guides = [ax.plot([], [], "-", lw=1.6, color="#888480", zorder=2)[0] for _ in range(2)]
        self.blocks = [ax.plot([], [], "-", lw=1.3, color="#222", zorder=4)[0] for _ in range(2)]
        self.fingers = [ax.plot([], [], "-", lw=2.0, color="#4a4744", zorder=3)[0] for _ in range(2)]
        self.stems = [ax.plot([], [], "-", lw=2.0, color="#0f6e56", zorder=4)[0] for _ in range(2)]
        self.jaws = [ax.plot([], [], "-", lw=2.2, color="#0f6e56", zorder=4)[0] for _ in range(2)]
        self.pins = [ax.plot([], [], "o", ms=5, color="#222", zorder=6)[0] for _ in range(2)]
        self.branch = ax.plot([], [], "o", ms=6, color="#111", zorder=6)[0]
        self._artists = [
            self.pinion_artist, self.rack_artist,
            *self.guides, *self.blocks, *self.fingers, *self.stems, *self.jaws, *self.pins,
            self.branch,
        ]

    def _draw_finger(
        self,
        side: int,
        state,
        pin_index: int,
        pivot: Tuple[float, float],
        guide_angle: float,
        mirror_y: bool,
    ) -> float:
        pin = (float(state[pin_index]), float(state[pin_index + 1]))
        angle = _finger_angle(pin, pivot)
        tip = (
            pivot[0] + self.model.jaw.pivot_to_tip * np.cos(angle),
            pivot[1] + self.model.jaw.pivot_to_tip * np.sin(angle),
        )
        self.fingers[side].set_data([pin[0], tip[0]], [pin[1], tip[1]])
        self.stems[side].set_data(*rotate_points(pivot, angle, self.model.jaw.stem, mirror_y=mirror_y))
        self.jaws[side].set_data(*rotate_points(pivot, angle, self.model.jaw.v_face, mirror_y=mirror_y))
        self.blocks[side].set_data(*oriented_box(
            pin[0], pin[1], self._block_length, self._block_width, guide_angle,
        ))
        self.pins[side].set_data([pin[0]], [pin[1]])
        return angle

    def update(self, frame: int) -> List[Any]:
        model = self.model
        drive = model.drive
        state = self.solution.y[:, frame]
        branch_x = float(state[drive.rack_x_index])
        theta = float(state[drive.angle_index])

        self.pinion_artist.set_data(*gear_outline(
            drive.pinion_center[0], drive.pinion_center[1], drive.pinion_radius, theta,
        ))
        rack_center = branch_x - drive.rack_length / 2.0
        self.rack_artist.set_data(*rack_outline(
            rack_center, drive.rack_y, drive.rack_length, drive.rack_height,
        ))
        self.branch.set_data([branch_x], [drive.rack_y])

        for guide, sign in zip(self.guides, (1.0, -1.0)):
            angle = sign * model.guides.angle
            guide.set_data(
                [branch_x, branch_x + model.guides.length * np.cos(angle)],
                [drive.rack_y, drive.rack_y + model.guides.length * np.sin(angle)],
            )

        upper = self._draw_finger(
            0, state, model.pins.upper_index, model.pivots.upper, model.guides.angle, False,
        )
        self._draw_finger(
            1, state, model.pins.lower_index, model.pivots.lower, -model.guides.angle, True,
        )

        self._info_text.set_text(
            f"x = {branch_x * 1e3:5.1f} mm   jaw = {_wrap_degrees(upper):5.1f}°\n"
            f"|C|_max = {self._constraint_drift[frame]:.2e} m",
        )
        return self._blit_artists()
