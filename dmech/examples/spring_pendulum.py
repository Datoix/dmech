from dataclasses import dataclass

from dmech import FixPoint, Gravity2D, Point, SpringForce, System
from dmech import models
from dmech.graphics import Animator, SpringView
from dmech.integrator import integrate_system


@dataclass
class SpringPendulumConfig:
    system: System
    spring_k: float
    rest_length: float
    gravity: float
    view_radius: float


def build() -> SpringPendulumConfig:
    spring_k = 40.0
    rest_length = 1.0
    bob_mass = 2.0
    gravity = 9.81
    l_eq = rest_length + bob_mass * gravity / spring_k

    pivot = Point("pivot", mass=1.0, xy=(0.0, 0.0))
    bob1 = Point("bob1", mass=bob_mass, xy=(0.6, -l_eq))
    bob2 = Point("bob2", mass=bob_mass, xy=(-0.4, -l_eq * 2.0))

    system = System()
    for body in (pivot, bob1, bob2):
        system.add_body(body)
    system.add_joint(FixPoint("pin", pivot, (0.0, 0.0)))
    for body in (pivot, bob1, bob2):
        system.add_force(Gravity2D(body, g=gravity))
    system.add_force(SpringForce(pivot, bob1, rest_length=rest_length, stiffness=spring_k))
    system.add_force(SpringForce(bob1, bob2, rest_length=rest_length, stiffness=spring_k))
    system.initialize()

    return SpringPendulumConfig(
        system=system,
        spring_k=spring_k,
        rest_length=rest_length,
        gravity=gravity,
        view_radius=l_eq * 2 + 0.8,
    )


def run(_args=None):
    config = build()
    model = models.SpringModel.from_config(config)
    traj = integrate_system(config.system, fps=model.fps)
    print("Calculation complete! Playing animation...")
    Animator(traj.t, SpringView(model, traj, config.system)).run()
