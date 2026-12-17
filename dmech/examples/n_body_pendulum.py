import math
from dataclasses import dataclass

from dmech import FixPoint, Gravity2D, Point, Rod, System
from dmech import models
from dmech.graphics import Animator, RodView
from dmech.integrator import integrate_system


@dataclass
class NBodyPendulumConfig:
    system: System
    rod_lengths: tuple[float, ...]
    gravity: float
    view_radius: float
    title: str = "N-Body Pendulum"


def build(n: int = 5) -> NBodyPendulumConfig:
    gravity = 9.81
    rod_lengths = [1.0 * (0.9**i) for i in range(n)]
    masses = [1.5 * (0.8**i) for i in range(n)]
    theta0 = math.pi / 2 + 0.5
    angles = [theta0 + 0.4 * i for i in range(n)]

    pivot = Point("pivot", mass=1.0, xy=(0.0, 0.0))
    bobs = []
    cx, cy = 0.0, 0.0
    for i, mass in enumerate(masses):
        cx += rod_lengths[i] * math.cos(angles[i])
        cy += rod_lengths[i] * math.sin(angles[i])
        bobs.append(Point(f"bob{i + 1}", mass=mass, xy=(cx, cy)))

    system = System()
    system.add_body(pivot)
    for bob in bobs:
        system.add_body(bob)
    system.add_joint(FixPoint("pin", pivot, (0.0, 0.0)))

    prev = pivot
    for i, bob in enumerate(bobs):
        system.add_joint(Rod(f"rod{i + 1}", prev, bob, rod_lengths[i]))
        prev = bob
    for bob in bobs:
        system.add_force(Gravity2D(bob, g=gravity))
    system.initialize()

    return NBodyPendulumConfig(
        system=system,
        rod_lengths=tuple(rod_lengths),
        gravity=gravity,
        view_radius=sum(rod_lengths) * 1.15,
        title=f"{n}-Body Pendulum",
    )


def run(_args=None):
    n = getattr(_args, "n", 5) if _args is not None else 5
    config = build(n)
    model = models.RodModel.from_config(config)
    traj = integrate_system(config.system, fps=model.fps)
    print("Calculation complete! Playing animation...")
    Animator(traj.t, RodView(model, traj)).run()
