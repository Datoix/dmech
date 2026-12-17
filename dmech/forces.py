from abc import ABC, abstractmethod
from typing import List

import jax.numpy as jnp

from dmech.bodies import Body, Point, Slider1D


class Force(ABC):
    """Generalized force. evaluate() may use positions and velocities."""

    name: str = ""

    @abstractmethod
    def get_indices(self) -> List[int]:
        """Global DOF indices this force writes into."""

    @abstractmethod
    def evaluate(self, q: jnp.ndarray, q_dot: jnp.ndarray) -> jnp.ndarray:
        """Force values aligned with get_indices()."""


class ConstantForce(Force):
    """Coordinate-independent force or torque on one DOF."""

    def __init__(self, body: Body, coord: int, value: float, name: str = ""):
        self.body = body
        self.coord = coord
        self.value = float(value)
        self.name = name or f"const_{body.name}_{coord}"

    def get_indices(self) -> List[int]:
        return [self.body.index + self.coord]

    def evaluate(self, q: jnp.ndarray, q_dot: jnp.ndarray) -> jnp.ndarray:
        return jnp.array([self.value])


class Gravity2D(Force):
    """Downward gravity on a Point's y DOF: F_y = -m g."""

    def __init__(self, body: Point, g: float = 9.81, name: str = ""):
        self.body = body
        self.g = float(g)
        self.name = name or f"gravity_{body.name}"

    def get_indices(self) -> List[int]:
        return [self.body.index + 1]

    def evaluate(self, q: jnp.ndarray, q_dot: jnp.ndarray) -> jnp.ndarray:
        return jnp.array([-self.body.mass[1] * self.g])


class SpringForce(Force):
    """Hooke spring between two Points (no damping)."""

    def __init__(
        self,
        body_a: Point,
        body_b: Point,
        rest_length: float,
        stiffness: float,
        name: str = "",
    ):
        self.body_a = body_a
        self.body_b = body_b
        self.rest_length = float(rest_length)
        self.stiffness = float(stiffness)
        self.name = name or f"spring_{body_a.name}_{body_b.name}"

    def get_indices(self) -> List[int]:
        ia, ib = self.body_a.index, self.body_b.index
        return [ia, ia + 1, ib, ib + 1]

    def evaluate(self, q: jnp.ndarray, q_dot: jnp.ndarray) -> jnp.ndarray:
        ia, ib = self.body_a.index, self.body_b.index
        xa, ya = q[ia], q[ia + 1]
        xb, yb = q[ib], q[ib + 1]
        dx, dy = xb - xa, yb - ya
        dist = jnp.sqrt(dx**2 + dy**2 + 1e-8)
        magnitude = self.stiffness * (dist - self.rest_length)
        ux, uy = dx / dist, dy / dist
        return jnp.array([
            magnitude * ux, magnitude * uy,
            -magnitude * ux, -magnitude * uy,
        ])


class CoordinateSpring(Force):
    """Restoring force on one coordinate: F = -k (q - rest) - c q_dot."""

    def __init__(
        self,
        body: Body,
        coord: int,
        rest: float,
        stiffness: float,
        damping: float = 0.0,
        name: str = "",
    ):
        self.body = body
        self.coord = coord
        self.rest = float(rest)
        self.stiffness = float(stiffness)
        self.damping = float(damping)
        self.name = name or f"coord_spring_{body.name}"

    def get_indices(self) -> List[int]:
        return [self.body.index + self.coord]

    def evaluate(self, q: jnp.ndarray, q_dot: jnp.ndarray) -> jnp.ndarray:
        i = self.body.index + self.coord
        return jnp.array([
            -self.stiffness * (q[i] - self.rest) - self.damping * q_dot[i]
        ])
