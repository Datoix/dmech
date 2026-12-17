import math

import jax
import jax.numpy as jnp
import numpy as np

from dmech import Distance, Entity, Fixed, GearRatio, PointOnLine, RackPinion, System


def _assembled(*parts):
    system = System()
    for part in parts:
        if hasattr(part, "mass"):
            system.add_entity(part)
        else:
            system.add_constraint(part)
    system.initialize()
    return system


def test_fixed_holds_point():
    pivot = Entity(mass=[1.0, 1.0])
    pivot[0], pivot[1] = 0.1, -0.2
    pin = Fixed([0.0, 0.0])
    pin.fix(pivot)
    system = _assembled(pivot, pin)
    c = np.array(system._global_constraints(jnp.array([0.1, -0.2])))
    assert np.allclose(c, [0.1, -0.2])
    c0 = np.array(system._global_constraints(jnp.array([0.0, 0.0])))
    assert np.allclose(c0, 0.0)


def test_distance_zero_on_circle():
    a = Entity(mass=[1.0, 1.0])
    b = Entity(mass=[1.0, 1.0])
    a[0], a[1] = 0.0, 0.0
    b[0], b[1] = 3.0, 4.0
    rod = Distance(5.0)
    rod.link(a, b)
    system = _assembled(a, b, rod)
    c = float(system._global_constraints(system.coords)[0])
    assert abs(c) < 1e-8


def test_gear_ratio_opposite_spin():
    g1 = Entity(mass=[1.0])
    g2 = Entity(mass=[1.0])
    mesh = GearRatio(2.0, 1.0)
    mesh.mesh(g1, g2)
    system = _assembled(g1, g2, mesh)
    q = jnp.array([0.5, -1.0])
    assert abs(float(system._global_constraints(q)[0])) < 1e-12


def test_rack_pinion_rolling():
    rack = Entity(mass=[1.0])
    pinion = Entity(mass=[1.0])
    rack[0] = 0.3
    pinion[0] = 0.6
    coupling = RackPinion(0.5)
    coupling.connect(rack, pinion)
    system = _assembled(rack, pinion, coupling)
    assert abs(float(system._global_constraints(system.coords)[0])) < 1e-12


def test_point_on_line_and_jacobian():
    guide = Entity(mass=[1.0])
    point = Entity(mass=[1.0, 1.0])
    angle = math.pi / 4
    guide[0] = 0.0
    point[0] = math.cos(angle)
    point[1] = math.sin(angle)
    slot = PointOnLine(angle)
    slot.connect(guide, point)
    system = _assembled(guide, point, slot)
    c = float(system._global_constraints(system.coords)[0])
    assert abs(c) < 1e-8
    j = jax.jacobian(system._global_constraints)(system.coords)
    assert float(jnp.linalg.norm(j)) > 0.0
