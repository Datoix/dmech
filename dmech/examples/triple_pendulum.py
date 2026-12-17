import math
from dataclasses import dataclass

from dmech import FixPoint, Gravity2D, Point, Rod, System
from dmech import models
from dmech.graphics import Animator, RodView
from dmech.integrator import integrate_system


@dataclass
class TriplePendulumConfig:
    system: System
    rod_lengths: tuple[float, float, float]
    gravity: float
    view_radius: float
    title: str = "Triple Pendulum"


def build() -> TriplePendulumConfig:
    l1, l2, l3 = 1.0, 0.9, 0.8
    m1, m2, m3 = 1.5, 1.0, 0.8
    gravity = 9.81
    theta1 = math.pi / 2 + 0.4
    theta2 = math.pi / 2 + 1.2
    theta3 = math.pi / 2 + 0.8

    pivot = Point("pivot", mass=1.0, xy=(0.0, 0.0))
    bob1 = Point("bob1", mass=m1, xy=(l1 * math.cos(theta1), l1 * math.sin(theta1)))
    bob2 = Point(
        "bob2",
        mass=m2,
        xy=(
            bob1.q0[0] + l2 * math.cos(theta2),
            bob1.q0[1] + l2 * math.sin(theta2),
        ),
    )
    bob3 = Point(
        "bob3",
        mass=m3,
        xy=(
            bob2.q0[0] + l3 * math.cos(theta3),
            bob2.q0[1] + l3 * math.sin(theta3),
        ),
    )

    system = System()
    for body in (pivot, bob1, bob2, bob3):
        system.add_body(body)
    system.add_joint(FixPoint("pin", pivot, (0.0, 0.0)))
    system.add_joint(Rod("rod1", pivot, bob1, l1))
    system.add_joint(Rod("rod2", bob1, bob2, l2))
    system.add_joint(Rod("rod3", bob2, bob3, l3))
    for bob in (bob1, bob2, bob3):
        system.add_force(Gravity2D(bob, g=gravity))
    system.initialize()

    return TriplePendulumConfig(
        system=system,
        rod_lengths=(l1, l2, l3),
        gravity=gravity,
        view_radius=(l1 + l2 + l3) * 1.15,
    )


def run(_args=None):
    config = build()
    model = models.RodModel.from_config(config)
    traj = integrate_system(config.system, fps=model.fps)
    print("Calculation complete! Playing animation...")
    Animator(traj.t, RodView(model, traj, config.system)).run()
