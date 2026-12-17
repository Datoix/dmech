from dataclasses import dataclass

from dmech import ConstantForce, RackMesh, Rotor, Slider1D, System
from dmech import models
from dmech.graphics import Animator, RackPinionView
from dmech.integrator import integrate_system


@dataclass
class RackPinionConfig:
    system: System
    pinion_center: tuple[float, float]
    pinion_radius: float
    angle_index: int
    rack: models.RackSpec
    view_radius: float
    title: str = "Rack and Pinion"


def build() -> RackPinionConfig:
    radius = 0.5
    rack = Slider1D("rack", mass=2.0)
    pinion = Rotor("pinion", inertia=0.3)

    system = System()
    system.add_body(rack)
    system.add_body(pinion)
    system.add_joint(RackMesh("mesh", rack, pinion, radius))
    # Small force so the rack stays inside the view. Pinion is below the
    # rack: +x rolls counterclockwise, which matches x - r*theta.
    system.add_force(ConstantForce(rack, 0, 0.08, name="rack_push"))
    system.initialize()

    return RackPinionConfig(
        system=system,
        pinion_center=(0.0, -radius),
        pinion_radius=radius,
        angle_index=pinion.index,
        rack=models.RackSpec(y=0.0, length=3.0, height=0.15, x_index=rack.index),
        view_radius=2.0,
    )


def run(_args=None):
    config = build()
    model = models.RackPinionModel.from_config(config)
    traj = integrate_system(config.system, fps=model.fps, t_max=6.0)
    print("Calculation complete! Playing animation...")
    Animator(traj.t, RackPinionView(model, traj, config.system)).run()
