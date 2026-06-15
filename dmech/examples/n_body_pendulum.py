import math
from dataclasses import dataclass

import jax.numpy as jnp

from dmech import ConstantForce, Distance, Entity, Fixed, System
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

    pivot = Entity(mass=[1.0, 1.0])
    bobs = [Entity(mass=[m, m]) for m in masses]

    pivot[0], pivot[1] = 0.0, 0.0

    # Initialize bob positions via cumulative sum of rod vectors
    cx, cy = 0.0, 0.0
    for i, bob in enumerate(bobs):
        cx += rod_lengths[i] * math.cos(angles[i])
        cy += rod_lengths[i] * math.sin(angles[i])
        bob[0] = cx
        bob[1] = cy

    system = System()
    system.add_entity(pivot)
    for bob in bobs:
        system.add_entity(bob)

    pin = Fixed([0.0, 0.0])
    pin.add_entity(pivot)
    pin.map_coords(jnp.array([[0, 0], [0, 1]]))
    system.add_constraint(pin)

    # Link pivot -> bob0, bob0 -> bob1, ...
    prev = pivot
    for i, bob in enumerate(bobs):
        rod = Distance(rod_lengths[i])
        rod.link(prev, bob)
        system.add_constraint(rod)
        prev = bob

    for bob in bobs:
        system.add_force(ConstantForce(bob, 1, -gravity * bob.mass[0]))

    system.initialize()

    total_length = sum(rod_lengths)

    return NBodyPendulumConfig(
        system=system,
        rod_lengths=tuple(rod_lengths),
        gravity=gravity,
        view_radius=total_length * 1.15,
        title=f"{n}-Body Pendulum",
    )


def run(_args=None):
    n = getattr(_args, "n", 5) if _args is not None else 5
    config = build(n)
    model = models.RodModel.from_config(config)
    solution, t_eval = integrate_system(config.system, fps=model.fps)
    print("Calculation complete! Playing animation...")
    Animator(t_eval, RodView(model, solution)).run()