import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp

from dmech.system import System
from dmech.trajectory import Trajectory


def integrate_system(
    system: System,
    t_max: float = 8.0,
    fps: int = 60,
    rtol: float = 1e-7,
    atol: float = 1e-9,
    method: str = "RK45",
    q_dot0: np.ndarray | None = None,
) -> Trajectory:
    """Integrate an initialized System and return a Trajectory with λ at sample times."""
    n_coords = len(system.coords)
    v0 = np.zeros(n_coords) if q_dot0 is None else np.asarray(q_dot0, dtype=np.float64)
    y0 = np.concatenate([np.array(system.coords, dtype=np.float64), v0])
    t_eval = np.linspace(0.0, t_max, int(t_max * fps))

    def dynamics(_t: float, y: np.ndarray) -> np.ndarray:
        q = jnp.array(y[:n_coords], dtype=jnp.float64)
        q_dot = jnp.array(y[n_coords:], dtype=jnp.float64)
        q_ddot, _ = system.solve(q, q_dot)
        return np.concatenate([np.array(q_dot), np.array(q_ddot)])

    solution = solve_ivp(
        dynamics,
        [0.0, t_max],
        y0,
        t_eval=t_eval,
        method=method,
        rtol=rtol,
        atol=atol,
    )
    if not solution.success:
        reached = float(solution.t[-1]) if len(solution.t) else 0.0
        raise RuntimeError(
            f"integration failed at t={reached:.4g}: {solution.message}"
        )

    q = np.array(solution.y[:n_coords], dtype=np.float64)
    q_dot = np.array(solution.y[n_coords:], dtype=np.float64)

    # Re-solve at samples so λ and q̈ match the plotted poses exactly.
    m = sum(joint.size for joint in system.joints)
    q_ddot = np.zeros_like(q)
    lam = np.zeros((m, q.shape[1]), dtype=np.float64)
    for i in range(q.shape[1]):
        qi = jnp.array(q[:, i])
        vi = jnp.array(q_dot[:, i])
        ai, li = system.solve(qi, vi)
        q_ddot[:, i] = np.array(ai)
        if m:
            lam[:, i] = np.array(li)

    return Trajectory(
        t=np.array(solution.t, dtype=np.float64),
        q=q,
        q_dot=q_dot,
        q_ddot=q_ddot,
        lam=lam,
        system=system,
    )
