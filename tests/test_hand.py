import numpy as np

from dmech.examples import hand
from dmech.integrator import integrate_system


def test_hand_closed_pose_and_motion():
    config = hand.build()
    system = config.system
    c0 = np.array(system.constraint_values(system.coords))
    assert np.max(np.abs(c0)) < 1e-6

    traj = integrate_system(system, t_max=4.0, fps=40)
    x = traj.coord("rack")
    assert x.max() > 0.01
    assert x[-1] < x.max() * 0.5

    yu = traj.coord("pin_u", 1)
    yl = traj.coord("pin_l", 1)
    assert np.max(np.abs(yu + yl)) < 1e-9

    pivot_force = traj.reaction("pivot_u_fix", frame=10)
    assert len(pivot_force["force"]) == 2
