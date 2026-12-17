from dataclasses import dataclass

from dmech import ConstantForce, GearMesh, Rotor, System
from dmech import models
from dmech.graphics import Animator, GearView
from dmech.integrator import integrate_system


@dataclass
class GearPairConfig:
    system: System
    gear_centers: tuple[tuple[float, float], ...]
    gear_radii: tuple[float, ...]
    angle_indices: tuple[int, ...]
    view_radius: float
    title: str = "Meshed Gear Pair"


def build() -> GearPairConfig:
    r1, r2 = 0.6, 0.4
    separation = r1 + r2
    cx_a, cx_b = -separation / 2, separation / 2

    gear_a = Rotor("gear_a", inertia=0.8)
    gear_b = Rotor("gear_b", inertia=0.5)

    system = System()
    system.add_body(gear_a)
    system.add_body(gear_b)
    system.add_joint(GearMesh("mesh", gear_a, gear_b, r1, r2))
    system.add_force(ConstantForce(gear_a, 0, 2.0, name="drive_torque"))
    system.initialize()

    return GearPairConfig(
        system=system,
        gear_centers=((cx_a, 0.0), (cx_b, 0.0)),
        gear_radii=(r1, r2),
        angle_indices=(gear_a.index, gear_b.index),
        view_radius=separation * 1.4,
    )


def run(_args=None):
    config = build()
    model = models.GearModel.from_config(config)
    traj = integrate_system(config.system, fps=model.fps, t_max=6.0)
    print("Calculation complete! Playing animation...")
    Animator(traj.t, GearView(model, traj, config.system)).run()
