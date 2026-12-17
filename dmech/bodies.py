from typing import Sequence

import jax.numpy as jnp


class Body:
    """Named block of generalized coordinates with a diagonal mass contribution."""

    def __init__(self, name: str, masses: Sequence[float], q0: Sequence[float]):
        if len(masses) != len(q0):
            raise ValueError(f"{name}: masses and q0 must have the same length")
        self.name = name
        self.mass = [float(m) for m in masses]
        self.q0 = jnp.array(q0, dtype=jnp.float64)
        self.index: int | None = None

    @property
    def n_dofs(self) -> int:
        return len(self.mass)

    def set_q0(self, *values: float) -> None:
        self.q0 = jnp.array(values, dtype=jnp.float64)


class Point(Body):
    """Planar point mass with DOFs (x, y)."""

    def __init__(self, name: str, mass: float, xy: tuple[float, float] = (0.0, 0.0)):
        super().__init__(name, [mass, mass], xy)


class Slider1D(Body):
    """Prismatic coordinate along x (or any 1-D DOF)."""

    def __init__(self, name: str, mass: float, x: float = 0.0):
        super().__init__(name, [mass], [x])


class Rotor(Body):
    """Rotational inertia with DOF theta."""

    def __init__(self, name: str, inertia: float, theta: float = 0.0):
        super().__init__(name, [inertia], [theta])
