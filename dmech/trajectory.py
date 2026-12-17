from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp
import numpy as np

from dmech.system import System


@dataclass
class Trajectory:
    """Sampled solution of an initialized System, including constraint multipliers."""

    t: np.ndarray
    q: np.ndarray
    q_dot: np.ndarray
    q_ddot: np.ndarray
    lam: np.ndarray
    system: System

    @property
    def y(self) -> np.ndarray:
        """solve_ivp-compatible stack [q; q_dot] with shape (2n, T)."""
        return np.vstack([self.q, self.q_dot])

    def constraint_drift(self) -> np.ndarray:
        drifts = []
        for i in range(self.q.shape[1]):
            c = self.system.constraint_values(jnp.array(self.q[:, i]))
            drifts.append(float(np.max(np.abs(np.array(c)))))
        return np.array(drifts)

    def coord(self, body_name: str, dof: int = 0) -> np.ndarray:
        body = self.system.body(body_name)
        return self.q[body.index + dof]

    def reaction(self, joint_name: str, frame: int | None = None) -> Any:
        joint = self.system.joint(joint_name)
        if frame is not None:
            return joint.reaction(
                jnp.array(self.q[:, frame]),
                jnp.array(self.lam[:, frame]),
            )
        return [
            joint.reaction(jnp.array(self.q[:, i]), jnp.array(self.lam[:, i]))
            for i in range(self.q.shape[1])
        ]
