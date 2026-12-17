import numpy as np

from dmech.examples import hand
from dmech.integrator import integrate_system


def test_hand_closed_pose_and_motion():
    config = hand.build()
    system = config.system
    c0 = np.array(system._global_constraints(system.coords))
    assert np.max(np.abs(c0)) < 1e-6

    solution, t = integrate_system(system, t_max=4.0, fps=40)
    x = solution.y[config.drive.rack_x_index]
    assert x.max() > 0.01
    # Spring oscillation: after opening, rack returns toward the closed side.
    assert x[-1] < x.max() * 0.5

    yu = solution.y[config.pins.upper_index + 1]
    yl = solution.y[config.pins.lower_index + 1]
    assert np.max(np.abs(yu + yl)) < 1e-9
