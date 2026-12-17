from abc import ABC, abstractmethod
from typing import Any

import jax
import jax.numpy as jnp

from dmech.bodies import Body, Point, Rotor, Slider1D


class Joint(ABC):
    """Named holonomic constraint block C(q) = 0 with a reaction readout."""

    def __init__(self, name: str):
        self.name = name
        self._cached_indices: jnp.ndarray | None = None
        self.lam_offset: int = 0

    @property
    @abstractmethod
    def size(self) -> int:
        """Number of scalar constraint equations."""

    @abstractmethod
    def dof_indices(self) -> list[int]:
        """Global DOF indices this joint's evaluate() consumes, in order."""

    @abstractmethod
    def evaluate(self, coords: jnp.ndarray) -> jnp.ndarray:
        """Constraint residual from the local coordinate slice."""

    def cache_indices(self) -> None:
        self._cached_indices = jnp.array(self.dof_indices(), dtype=jnp.int32)

    def residual(self, q: jnp.ndarray) -> jnp.ndarray:
        return self.evaluate(q[self._cached_indices])

    def reaction(self, q: jnp.ndarray, lam: jnp.ndarray) -> dict[str, Any]:
        """Map this joint's λ slice to a readable reaction.

        Generalized constraint force on the joint DOFs is Jᵀλ (matches the KKT form
        M q̈ = Q + Jᵀλ).
        """
        lam_j = lam[self.lam_offset : self.lam_offset + self.size]
        jac = jax.jacobian(self.evaluate)(q[self._cached_indices])
        generalized = jac.T @ lam_j
        return self._format_reaction(q, lam_j, generalized)

    @abstractmethod
    def _format_reaction(
        self, q: jnp.ndarray, lam_j: jnp.ndarray, generalized: jnp.ndarray,
    ) -> dict[str, Any]:
        ...


class FixPoint(Joint):
    """Hold a Point at a fixed world position."""

    def __init__(self, name: str, body: Point, xy: tuple[float, float]):
        super().__init__(name)
        self.body = body
        self.target = jnp.array(xy, dtype=jnp.float64)

    @property
    def size(self) -> int:
        return 2

    def dof_indices(self) -> list[int]:
        i = self.body.index
        return [i, i + 1]

    def evaluate(self, coords: jnp.ndarray) -> jnp.ndarray:
        return coords - self.target

    def _format_reaction(self, q, lam_j, generalized):
        return {
            "force": (float(generalized[0]), float(generalized[1])),
            "lambda": (float(lam_j[0]), float(lam_j[1])),
        }


class Rod(Joint):
    """Fixed distance between two Points."""

    def __init__(self, name: str, a: Point, b: Point, length: float):
        super().__init__(name)
        self.a = a
        self.b = b
        self.length = float(length)

    @property
    def size(self) -> int:
        return 1

    def dof_indices(self) -> list[int]:
        ia, ib = self.a.index, self.b.index
        return [ia, ia + 1, ib, ib + 1]

    def evaluate(self, coords: jnp.ndarray) -> jnp.ndarray:
        x1, y1, x2, y2 = coords
        dist = jnp.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2 + 1e-8)
        return jnp.atleast_1d(dist - self.length)

    def _format_reaction(self, q, lam_j, generalized):
        # Tension along the rod: positive λ tends to push endpoints apart for C = |r|-L.
        return {
            "tension": float(lam_j[0]),
            "force_on_a": (float(generalized[0]), float(generalized[1])),
            "force_on_b": (float(generalized[2]), float(generalized[3])),
        }


class SlideOnRay(Joint):
    """Point stays on the ray through (x_slider, 0) at a fixed angle."""

    def __init__(self, name: str, origin: Slider1D, point: Point, angle: float):
        super().__init__(name)
        self.origin = origin
        self.point = point
        angle = jnp.float64(angle)
        self.sin_a = jnp.sin(angle)
        self.cos_a = jnp.cos(angle)
        self.angle = float(angle)

    @property
    def size(self) -> int:
        return 1

    def dof_indices(self) -> list[int]:
        return [self.origin.index, self.point.index, self.point.index + 1]

    def evaluate(self, coords: jnp.ndarray) -> jnp.ndarray:
        x_line, x, y = coords
        return jnp.atleast_1d((x - x_line) * self.sin_a - y * self.cos_a)

    def _format_reaction(self, q, lam_j, generalized):
        # Unit normal to the ray (sin, -cos) in the plane of (x_point, y).
        return {
            "normal_force": float(lam_j[0]),
            "force_on_origin": float(generalized[0]),
            "force_on_point": (float(generalized[1]), float(generalized[2])),
        }


class RackMesh(Joint):
    """Rolling without slip: x - r*theta = phase."""

    def __init__(
        self,
        name: str,
        rack: Slider1D,
        pinion: Rotor,
        radius: float,
        phase: float = 0.0,
    ):
        super().__init__(name)
        self.rack = rack
        self.pinion = pinion
        self.radius = jnp.float64(radius)
        self.phase = jnp.float64(phase)

    @property
    def size(self) -> int:
        return 1

    def dof_indices(self) -> list[int]:
        return [self.rack.index, self.pinion.index]

    def evaluate(self, coords: jnp.ndarray) -> jnp.ndarray:
        return jnp.atleast_1d(coords[0] - self.radius * coords[1] - self.phase)

    def _format_reaction(self, q, lam_j, generalized):
        return {
            "force_on_rack": float(generalized[0]),
            "torque_on_pinion": float(generalized[1]),
            "lambda": float(lam_j[0]),
        }


class GearMesh(Joint):
    """External gear mesh: r1*theta1 + r2*theta2 = phase."""

    def __init__(
        self,
        name: str,
        gear_a: Rotor,
        gear_b: Rotor,
        r1: float,
        r2: float,
        phase: float = 0.0,
    ):
        super().__init__(name)
        self.gear_a = gear_a
        self.gear_b = gear_b
        self.r1 = jnp.float64(r1)
        self.r2 = jnp.float64(r2)
        self.phase = jnp.float64(phase)

    @property
    def size(self) -> int:
        return 1

    def dof_indices(self) -> list[int]:
        return [self.gear_a.index, self.gear_b.index]

    def evaluate(self, coords: jnp.ndarray) -> jnp.ndarray:
        return jnp.atleast_1d(self.r1 * coords[0] + self.r2 * coords[1] - self.phase)

    def _format_reaction(self, q, lam_j, generalized):
        return {
            "torque_on_a": float(generalized[0]),
            "torque_on_b": float(generalized[1]),
            "lambda": float(lam_j[0]),
        }
