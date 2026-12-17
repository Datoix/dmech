import numpy as np

from dmech.examples import pendulum
from dmech.integrator import integrate_system


def test_pendulum_constraint_and_energy():
    config = pendulum.build()
    system = config.system
    solution, _ = integrate_system(system, t_max=1.5, fps=40)
    n = len(system.coords)
    q = solution.y[:n]
    v = solution.y[n:]

    drifts = []
    for i in range(0, q.shape[1], 5):
        c = np.array(system._global_constraints(q[:, i]))
        drifts.append(np.max(np.abs(c)))
    assert max(drifts) < 1e-5

    masses = np.array([m for entity in system.entities for m in entity.mass])
    ke = 0.5 * np.sum(masses[:, None] * v**2, axis=0)
    pe = masses[1] * config.gravity * q[1] + masses[3] * config.gravity * q[3]
    energy = ke + pe
    assert np.max(np.abs(energy - energy[0])) < 5e-3
