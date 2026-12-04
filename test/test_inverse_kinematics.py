"""Checks for Explicit Blending and URDF-limited integration."""

import numpy as np
import pytest

from me133a_project.inverse_kinematics import blended_inverse, integrate_limited


def test_well_conditioned_geometric_jacobian():
    rng = np.random.default_rng(133)
    J = rng.normal(size=(6, 7))
    assert np.linalg.svd(J, compute_uv=False)[-1] > 0.1
    np.testing.assert_allclose(blended_inverse(J), np.linalg.pinv(J), atol=1e-12)


def test_singular_gains_and_threshold_continuity():
    delta = 1e-9
    sigmas = [0., .05, .1 - delta, .1, .1 + delta, 2.]
    J = np.column_stack((np.diag(sigmas), np.zeros(6)))
    inverse = blended_inverse(J)
    gains = [0., 5., (.1 - delta) / .1**2, 10., 1. / (.1 + delta), .5]
    np.testing.assert_allclose(inverse, np.vstack((np.diag(gains), np.zeros(6))), atol=1e-13)
    assert np.linalg.norm(inverse, ord=2) == pytest.approx(10.)
    np.testing.assert_allclose(inverse.diagonal()[2:5], 10., rtol=2e-8)


def test_rate_and_position_limits():
    q, qdot = integrate_limited(
        np.array([0.95, 0.10, 0.10]), np.array([4.0, 2.0, 1.0]), 0.25,
        np.ones(3), np.array([[-1.0, 1.0]] * 3),
    )
    np.testing.assert_allclose(q, [1.0, 0.225, 0.1625])
    np.testing.assert_allclose(qdot, [0.2, 0.5, 0.25])
