import math

import jax
import jax.numpy as jnp
import numpy as np

from dmech import (
    FixPoint,
    GearMesh,
    Point,
    RackMesh,
    Rod,
    Rotor,
    SlideOnRay,
    Slider1D,
    System,
)


def test_fix_point_holds():
    pivot = Point("pivot", mass=1.0, xy=(0.1, -0.2))
    system = System()
    system.add_body(pivot)
    system.add_joint(FixPoint("pin", pivot, (0.0, 0.0)))
    system.initialize()
    c = np.array(system.constraint_values(jnp.array([0.1, -0.2])))
    assert np.allclose(c, [0.1, -0.2])


def test_rod_zero_on_circle():
    a = Point("a", mass=1.0, xy=(0.0, 0.0))
    b = Point("b", mass=1.0, xy=(3.0, 4.0))
    system = System()
    system.add_body(a)
    system.add_body(b)
    system.add_joint(Rod("rod", a, b, 5.0))
    system.initialize()
    c = float(system.constraint_values(system.coords)[0])
    assert abs(c) < 1e-8


def test_gear_mesh_opposite_spin():
    g1 = Rotor("g1", inertia=1.0, theta=0.5)
    g2 = Rotor("g2", inertia=1.0, theta=-1.0)
    system = System()
    system.add_body(g1)
    system.add_body(g2)
    system.add_joint(GearMesh("mesh", g1, g2, 2.0, 1.0))
    system.initialize()
    assert abs(float(system.constraint_values(system.coords)[0])) < 1e-12


def test_rack_mesh_rolling():
    rack = Slider1D("rack", mass=1.0, x=0.3)
    pinion = Rotor("pinion", inertia=1.0, theta=0.6)
    system = System()
    system.add_body(rack)
    system.add_body(pinion)
    system.add_joint(RackMesh("mesh", rack, pinion, 0.5))
    system.initialize()
    assert abs(float(system.constraint_values(system.coords)[0])) < 1e-12


def test_slide_on_ray_and_jacobian():
    guide = Slider1D("guide", mass=1.0)
    point = Point("point", mass=1.0)
    angle = math.pi / 4
    point.set_q0(math.cos(angle), math.sin(angle))
    system = System()
    system.add_body(guide)
    system.add_body(point)
    system.add_joint(SlideOnRay("slot", guide, point, angle))
    system.initialize()
    c = float(system.constraint_values(system.coords)[0])
    assert abs(c) < 1e-12
    j = jax.jacobian(system.constraint_values)(system.coords)
    assert float(jnp.linalg.norm(j)) > 0.0
