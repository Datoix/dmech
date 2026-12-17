import numpy as np

from dmech.examples import pendulum
from dmech.integrator import integrate_system


def test_pendulum_constraint_and_energy():
    config = pendulum.build()
    system = config.system
    traj = integrate_system(system, t_max=1.5, fps=40)

    assert np.max(traj.constraint_drift()) < 1e-5

    masses = np.array([m for body in system.bodies for m in body.mass])
    ke = 0.5 * np.sum(masses[:, None] * traj.q_dot**2, axis=0)
    pe = masses[1] * config.gravity * traj.q[1] + masses[3] * config.gravity * traj.q[3]
    energy = ke + pe
    assert np.max(np.abs(energy - energy[0])) < 5e-3

    reaction = traj.reaction("pin", frame=0)
    assert "force" in reaction
