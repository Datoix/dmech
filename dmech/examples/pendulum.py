import math
from dataclasses import dataclass

from dmech import FixPoint, Gravity2D, Point, Rod, System
from dmech import models
from dmech.graphics import Animator, RodView
from dmech.integrator import integrate_system


@dataclass
class PendulumConfig:
    system: System
    rod_length: float
    gravity: float
    view_radius: float
    title: str = "Simple Pendulum"


def build() -> PendulumConfig:
    rod_length = 1.0
    bob_mass = 1.5
    gravity = 9.81
    theta0 = math.pi / 2 + 0.5

    pivot = Point("pivot", mass=1.0, xy=(0.0, 0.0))
    bob = Point(
        "bob",
        mass=bob_mass,
        xy=(rod_length * math.cos(theta0), rod_length * math.sin(theta0)),
    )

    system = System()
    system.add_body(pivot)
    system.add_body(bob)
    system.add_joint(FixPoint("pin", pivot, (0.0, 0.0)))
    system.add_joint(Rod("rod", pivot, bob, rod_length))
    system.add_force(Gravity2D(bob, g=gravity))
    system.initialize()

    return PendulumConfig(
        system=system,
        rod_length=rod_length,
        gravity=gravity,
        view_radius=rod_length * 1.6,
    )


def run(_args=None):
    config = build()
    model = models.RodModel.from_config(config)
    traj = integrate_system(config.system, fps=model.fps)
    print("Calculation complete! Playing animation...")
    Animator(traj.t, RodView(model, traj, config.system)).run()
