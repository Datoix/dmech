from typing import Any, List, Tuple

import numpy as np
from matplotlib.patches import FancyArrowPatch

from dmech import models
from dmech.graphics.base import AnimationView, constraint_drift_series
from dmech.graphics.shapes import gear_outline, oriented_box, rack_outline, rotate_points
from dmech.system import System
from dmech.trajectory import Trajectory


def _finger_angle(pin: Tuple[float, float], pivot: Tuple[float, float]) -> float:
    """World angle of the tip half of the finger (from pivot through tip)."""
    return float(np.arctan2(pin[1] - pivot[1], pin[0] - pivot[0]) + np.pi)


def _wrap_degrees(angle: float) -> float:
    return (float(np.degrees(angle)) + 180.0) % 360.0 - 180.0


def _draw_ground_symbol(ax, x: float, y: float, outward: float) -> None:
    """Scheme-style hatched ground under a fixed pivot."""
    span = 0.012
    rise = 0.010
    base = y + outward * rise
    ax.plot([x - span, x + span], [base, base], color="#1f1f1f", lw=1.4, zorder=2)
    ax.plot([x - span, x, x + span], [base, y, base], color="#1f1f1f", lw=1.4, zorder=2)
    ax.plot(x, y, "o", ms=5, color="#1f1f1f", mfc="white", mew=1.4, zorder=6)
    for i in range(5):
        x0 = x - span + i * (2 * span / 4)
        ax.plot(
            [x0, x0 + 0.004],
            [base, base + outward * 0.005],
            color="#1f1f1f",
            lw=0.9,
            zorder=2,
        )


class HandView(AnimationView):
    """Scheme-like drawing of the P-(P-O-O) gripper, optionally with joint reactions."""

    _block_length = 0.014
    _block_width = 0.008
    _arrow_scale = 0.25  # metres per newton for overlay arrows

    def __init__(
        self,
        model: models.HandModel,
        solution: Any,
        system: System,
        *,
        show_reactions: bool = True,
    ):
        super().__init__(model, solution, system)
        self.show_reactions = show_reactions
        self._trajectory = solution if isinstance(solution, Trajectory) else None
        self._constraint_drift = (
            self._trajectory.constraint_drift()
            if self._trajectory is not None
            else constraint_drift_series(system, solution, self.n_coords)
        )

    def setup(self, ax) -> None:
        model = self.model
        ax.set_xlim(*model.frame.xlim)
        ax.set_ylim(*model.frame.ylim)
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_facecolor("#f7f5f1")
        for spine in ax.spines.values():
            spine.set_color("#cfc9c0")
        ax.tick_params(colors="#666", labelsize=8)
        ax.set_title(model.title, color="#222", fontsize=12, pad=10)
        self._setup_info_text(ax)

        workpiece = model.workpiece
        angles = np.linspace(0.0, 2.0 * np.pi, 120)
        ax.plot(
            workpiece.center[0] + workpiece.radius * np.cos(angles),
            workpiece.center[1] + workpiece.radius * np.sin(angles),
            "--", color="#6f93b8", lw=1.2, zorder=1,
        )
        _draw_ground_symbol(ax, model.pivots.upper[0], model.pivots.upper[1], 1.0)
        _draw_ground_symbol(ax, model.pivots.lower[0], model.pivots.lower[1], -1.0)

        self.pinion_artist = ax.plot([], [], "-", lw=1.6, color="#4c46a3", zorder=3)[0]
        self.rack_artist = ax.plot([], [], "-", lw=1.8, color="#6d6862", zorder=2)[0]
        self.guides = [ax.plot([], [], "-", lw=2.0, color="#8a847c", zorder=2)[0] for _ in range(2)]
        self.blocks = [ax.plot([], [], "-", lw=1.5, color="#222", zorder=4)[0] for _ in range(2)]
        self.fingers = [ax.plot([], [], "-", lw=2.4, color="#3d3a37", zorder=3)[0] for _ in range(2)]
        self.stems = [ax.plot([], [], "-", lw=2.4, color="#0b6b52", zorder=4)[0] for _ in range(2)]
        self.jaws = [ax.plot([], [], "-", lw=2.6, color="#0b6b52", zorder=4)[0] for _ in range(2)]
        self.pins = [ax.plot([], [], "o", ms=5.5, color="#222", mfc="white", mew=1.3, zorder=6)[0] for _ in range(2)]
        self.branch = ax.plot([], [], "o", ms=6.5, color="#111", zorder=6)[0]
        self._artists = [
            self.pinion_artist, self.rack_artist,
            *self.guides, *self.blocks, *self.fingers, *self.stems, *self.jaws, *self.pins,
            self.branch,
        ]

        self.reaction_arrows: List[FancyArrowPatch] = []
        if self.show_reactions:
            for _ in range(4):
                arrow = FancyArrowPatch(
                    (0.0, 0.0), (0.0, 0.0),
                    arrowstyle="-|>", mutation_scale=10, lw=1.4,
                    color="#b33a3a", zorder=7,
                )
                ax.add_patch(arrow)
                self.reaction_arrows.append(arrow)
                self._artists.append(arrow)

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

    def _set_reaction_arrow(self, index: int, origin, force_xy) -> None:
        fx, fy = force_xy
        tip = (
            origin[0] + self._arrow_scale * fx,
            origin[1] + self._arrow_scale * fy,
        )
        self.reaction_arrows[index].set_positions(origin, tip)

    def _update_reactions(self, frame: int) -> str:
        if not self.show_reactions or self._trajectory is None:
            return ""
        traj = self._trajectory
        upper = traj.reaction("pivot_u_fix", frame=frame)
        lower = traj.reaction("pivot_l_fix", frame=frame)
        guide_u = traj.reaction("guide_u", frame=frame)
        guide_l = traj.reaction("guide_l", frame=frame)

        self._set_reaction_arrow(0, self.model.pivots.upper, upper["force"])
        self._set_reaction_arrow(1, self.model.pivots.lower, lower["force"])

        pin_u = (
            float(traj.q[self.model.pins.upper_index, frame]),
            float(traj.q[self.model.pins.upper_index + 1, frame]),
        )
        pin_l = (
            float(traj.q[self.model.pins.lower_index, frame]),
            float(traj.q[self.model.pins.lower_index + 1, frame]),
        )
        self._set_reaction_arrow(2, pin_u, guide_u["force_on_point"])
        self._set_reaction_arrow(3, pin_l, guide_l["force_on_point"])

        fu = np.hypot(*upper["force"])
        drive = traj.reaction("drive", frame=frame)
        return f"\n|R_pivot|={fu:.3g} N   |F_rack|={abs(drive['force_on_rack']):.3g} N"

    def update(self, frame: int) -> List[Any]:
        model = self.model
        drive = model.drive
        state = self.solution.y[:, frame]
        branch_x = float(state[drive.rack_x_index])
        theta = float(state[drive.angle_index])

        self.pinion_artist.set_data(*gear_outline(
            drive.pinion_center[0], drive.pinion_center[1], drive.pinion_radius, theta, n_teeth=12,
        ))
        rack_center = branch_x - drive.rack_length / 2.0
        self.rack_artist.set_data(*rack_outline(
            rack_center, drive.rack_y, drive.rack_length, drive.rack_height, n_teeth=14,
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

        reaction_info = self._update_reactions(frame)
        self._info_text.set_text(
            f"x = {branch_x * 1e3:5.1f} mm   jaw = {_wrap_degrees(upper):5.1f}°\n"
            f"|C|_max = {self._constraint_drift[frame]:.2e} m{reaction_info}",
        )
        return self._blit_artists()
