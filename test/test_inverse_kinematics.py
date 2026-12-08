"""Checks for Explicit Blending and URDF-limited integration."""

import numpy as np
import pytest

from me133a_project.inverse_kinematics import (
    blended_inverse, constrained_rates, integrate_limited, joint_velocity_bounds,
)


def test_well_conditioned_geometric_jacobian():
    rng = np.random.default_rng(133)
    J = 10. * rng.normal(size=(6, 7))
    assert np.linalg.svd(J, compute_uv=False)[-1] > 1.0
    np.testing.assert_allclose(blended_inverse(J), np.linalg.pinv(J), atol=1e-12)


def test_singular_gains_and_threshold_continuity():
    delta = 1e-9
    sigmas = [0., .5, 1. - delta, 1., 1. + delta, 2.]
    J = np.column_stack((np.diag(sigmas), np.zeros(6)))
    inverse = blended_inverse(J)
    gains = [0., .5, 1. - delta, 1., 1. / (1. + delta), .5]
    np.testing.assert_allclose(inverse, np.vstack((np.diag(gains), np.zeros(6))), atol=1e-13)
    assert np.linalg.norm(inverse, ord=2) == pytest.approx(1.)
    np.testing.assert_allclose(inverse.diagonal()[2:5], 1., rtol=2e-8)


def test_rate_and_position_limits():
    q, qdot = integrate_limited(
        np.array([0.95, 0.10, 0.10]), np.array([4.0, 2.0, 1.0]), 0.25,
        np.ones(3), np.array([[-1.0, 1.0]] * 3),
    )
    np.testing.assert_allclose(q, [1.0, 0.225, 0.1625])
    np.testing.assert_allclose(qdot, [0.2, 0.5, 0.25])


def test_outward_rate_brakes_before_joint_limit():
    q = np.array([.9, -.9])
    limits = np.array([[-1., 1.], [-1., 1.]])
    speed = np.array([.2, .1])
    previous = speed
    for _ in range(120):
        lower, upper = joint_velocity_bounds(q, speed, limits, 2.)
        outward = np.array([upper[0], -lower[1]])
        assert np.all((outward >= 0.) & (outward <= previous))
        np.testing.assert_allclose(lower[0], -speed[0])
        np.testing.assert_allclose(upper[1], speed[1])
        q += .5 * np.array([upper[0], lower[1]])
        assert np.all(np.abs(q) <= 1.)
        previous = outward
    np.testing.assert_allclose(q, [1., -1.], atol=1e-12, rtol=0.)


@pytest.mark.parametrize('joint_cap, gap_rate, expected_progress', [
    (0., -.001, .075),
    (.1, -.01, .066),
])
def test_clearance_and_joint_limit_projection_uses_redundancy(joint_cap, gap_rate, expected_progress):
    J = np.array([[1., 1.]])
    inverse, null = blended_inverse(J, return_nullspace=True)
    np.testing.assert_allclose(inverse, [[.5], [.5]])
    np.testing.assert_allclose(J @ null, 0., atol=1e-12)
    # Both joints initially advance the tool. When either a joint stop or
    # a nearby surface limits one joint, the second can move instead.
    qdot = constrained_rates(
        np.array([.04, .04, 0.]), np.array([-.1, -.1, 0.]), np.array([joint_cap, .1, 0.]),
        null, np.array([[-1., 0., 0.]]), np.array([gap_rate]))
    assert -.005 < qdot[0] <= min(joint_cap, -gap_rate) + 1e-10
    assert expected_progress < qdot[1] <= .1
