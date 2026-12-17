from typing import Dict, List, Tuple

import jax
import jax.numpy as jnp

from dmech.bodies import Body
from dmech.forces import Force
from dmech.joints import Joint


class System:
    def __init__(self, ks: float = 150.0, kd: float = 20.0):
        """ks, kd are Baumgarte position/velocity stabilization gains."""
        self.ks = float(ks)
        self.kd = float(kd)
        self.bodies: List[Body] = []
        self.joints: List[Joint] = []
        self.forces: List[Force] = []
        self._bodies_by_name: Dict[str, Body] = {}
        self._joints_by_name: Dict[str, Joint] = {}
        self.coords: jnp.ndarray | None = None
        self.M: jnp.ndarray | None = None
        self._compiled_solve = None

    def add_body(self, body: Body) -> Body:
        if body.name in self._bodies_by_name:
            raise ValueError(f"duplicate body name: {body.name}")
        self.bodies.append(body)
        self._bodies_by_name[body.name] = body
        return body

    def add_joint(self, joint: Joint) -> Joint:
        if joint.name in self._joints_by_name:
            raise ValueError(f"duplicate joint name: {joint.name}")
        self.joints.append(joint)
        self._joints_by_name[joint.name] = joint
        return joint

    def add_force(self, force: Force) -> Force:
        self.forces.append(force)
        return force

    def body(self, name: str) -> Body:
        return self._bodies_by_name[name]

    def joint(self, name: str) -> Joint:
        return self._joints_by_name[name]

    def initialize(self) -> None:
        index = 0
        coords_builder: List[float] = []
        mass_builder: List[float] = []
        for body in self.bodies:
            body.index = index
            index += body.n_dofs
            coords_builder.extend([float(v) for v in body.q0])
            mass_builder.extend(body.mass)

        self.coords = jnp.array(coords_builder, dtype=jnp.float64)
        self.M = jnp.diag(jnp.array(mass_builder, dtype=jnp.float64))

        lam_offset = 0
        for joint in self.joints:
            joint.cache_indices()
            joint.lam_offset = lam_offset
            lam_offset += joint.size

        self._build_solver()

    def constraint_values(self, q: jnp.ndarray) -> jnp.ndarray:
        if not self.joints:
            return jnp.array([], dtype=jnp.float64)
        return jnp.concatenate([joint.residual(q) for joint in self.joints])

    def _generalized_forces(self, q: jnp.ndarray, q_dot: jnp.ndarray) -> jnp.ndarray:
        forces_arr = jnp.zeros_like(q)
        for force in self.forces:
            indices = jnp.array(force.get_indices(), dtype=jnp.int32)
            values = force.evaluate(q, q_dot)
            forces_arr = forces_arr.at[indices].add(values)
        return forces_arr

    def _build_solver(self) -> None:
        jacobian_fn = jax.jacobian(self.constraint_values)

        @jax.jit
        def solve_step(q: jnp.ndarray, q_dot: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
            M = self.M
            Q = self._generalized_forces(q, q_dot)
            ks, kd = self.ks, self.kd

            C = self.constraint_values(q)
            J, J_dot = jax.jvp(jacobian_fn, (q,), (q_dot,))
            C_dot = J @ q_dot

            n, m = M.shape[0], J.shape[0]
            if m == 0:
                q_ddot = jax.scipy.linalg.solve(M, Q)
                return q_ddot, jnp.array([], dtype=jnp.float64)

            top_row = jnp.block([M, -J.T])
            bottom_row = jnp.block([J, jnp.zeros((m, m))])
            KKT_matrix = jnp.vstack([top_row, bottom_row])
            KKT_rhs = jnp.concatenate([Q, (-J_dot @ q_dot) - (ks * C) - (kd * C_dot)])
            x = jax.scipy.linalg.solve(KKT_matrix, KKT_rhs)
            return x[:n], x[n:]

        self._compiled_solve = solve_step

    def solve(self, q: jnp.ndarray, q_dot: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        return self._compiled_solve(q, q_dot)
