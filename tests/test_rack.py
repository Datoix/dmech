import numpy as np

from dmech.examples import rack_pinion
from dmech.integrator import integrate_system


def test_rack_rolling_constraint():
    config = rack_pinion.build()
    traj = integrate_system(config.system, t_max=2.0, fps=30)
    x = traj.coord("rack")
    theta = traj.coord("pinion")
    residual = x - config.pinion_radius * theta
    assert np.max(np.abs(residual)) < 1e-8
    assert x[-1] > x[0]
