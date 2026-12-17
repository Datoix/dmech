from unittest.mock import patch

import numpy as np
import pytest

from dmech import Entity, System
from dmech.integrator import integrate_system


def test_integrator_raises_on_solve_ivp_failure():
    system = System()
    body = Entity(mass=[1.0])
    system.add_entity(body)
    system.initialize()

    class Failed:
        success = False
        message = "boom"
        t = np.array([0.25])
        y = np.zeros((2, 1))

    with patch("dmech.integrator.solve_ivp", return_value=Failed()):
        with pytest.raises(RuntimeError, match="integration failed"):
            integrate_system(system, t_max=1.0, fps=10)
