import math
from dataclasses import dataclass

import jax.numpy as jnp

from dmech import ConstantForce, Distance, Entity, Fixed, System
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

    pivot = Entity(mass=[1.0, 1.0])
    bob1 = Entity(mass=[m1, m1])
    bob2 = Entity(mass=[m2, m2])
    bob3 = Entity(mass=[m3, m3])

    pivot[0], pivot[1] = 0.0, 0.0
    bob1[0] = l1 * math.cos(theta1)
    bob1[1] = l1 * math.sin(theta1)
    bob2[0] = bob1[0] + l2 * math.cos(theta2)
    bob2[1] = bob1[1] + l2 * math.sin(theta2)
    bob3[0] = bob2[0] + l3 * math.cos(theta3)
    bob3[1] = bob2[1] + l3 * math.sin(theta3)

    system = System()
    system.add_entity(pivot)
    system.add_entity(bob1)
    system.add_entity(bob2)
    system.add_entity(bob3)

    pin = Fixed([0.0, 0.0])
    pin.add_entity(pivot)
    pin.map_coords(jnp.array([[0, 0], [0, 1]]))
    system.add_constraint(pin)

    rod1 = Distance(l1)
    rod1.link(pivot, bob1)
    system.add_constraint(rod1)

    rod2 = Distance(l2)
    rod2.link(bob1, bob2)
    system.add_constraint(rod2)

    rod3 = Distance(l3)
    rod3.link(bob2, bob3)
    system.add_constraint(rod3)

    for bob in (bob1, bob2, bob3):
        system.add_force(ConstantForce(bob, 1, -gravity * bob.mass[0]))

    system.initialize()

    return TriplePendulumConfig(
        system=system,
        rod_lengths=(l1, l2, l3),
        gravity=gravity,
        view_radius=(l1 + l2 + l3) * 1.2,
    )


def run(_args=None):
    config = build()
    model = models.RodModel.from_config(config)
    solution, t_eval = integrate_system(config.system, fps=model.fps)
    print("Calculation complete! Playing animation...")
    Animator(t_eval, RodView(model, solution)).run()
