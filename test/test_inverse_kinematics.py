"""Checks for the pseudoinverse and URDF-limited integration."""

import numpy as np
import pytest

from me133a_project.inverse_kinematics import integrate_limited, pseudoinverse_velocity


@pytest.mark.parametrize('last_sigma', [1.0, 1e-8, 0.0])
def test_pseudoinverse_velocity(last_sigma):
    J = np.c_[np.diag([1.0, 2.0, 3.0, 4.0, 5.0, last_sigma]), np.zeros(6)]
    qdot = pseudoinverse_velocity(J[:3], J[3:], np.ones(6))
    assert np.all(np.isfinite(qdot))
    projected_twist = np.ones(6)
    if last_sigma == 0.0:
        projected_twist[-1] = 0.0
        assert qdot[-2] == 0.0
    np.testing.assert_allclose(J @ qdot, projected_twist)
    assert qdot[-1] == 0.0


def test_rate_and_position_limits():
    q, qdot, rate_limited, position_limited = integrate_limited(
        np.array([0.95, 0.10, 0.10]), np.array([4.0, 2.0, 1.0]), 0.25,
        np.ones(3), np.array([[-1.0, 1.0]] * 3),
    )
    assert rate_limited and position_limited
    np.testing.assert_allclose(q, [1.0, 0.225, 0.1625])
    np.testing.assert_allclose(qdot, [0.2, 0.5, 0.25])
