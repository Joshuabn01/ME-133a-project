"""Numerical checks using known scaled Jacobian spectra."""

import numpy as np
import pytest

from me133a_project.singularity import jacobian_metrics, orientation_error_angle


def test_scaled_full_rank_jacobian():
    length = 7.11
    values = [6., 5., 4., 3., 2., 0.5]
    matrix = np.column_stack((np.diag(values), np.zeros(6)))
    result = jacobian_metrics(length * matrix[:3], matrix[3:], length)
    np.testing.assert_allclose(result.singular_values, values)
    assert result.sigma_min == pytest.approx(0.5)
    assert result.sigma_max == pytest.approx(6.)
    assert result.condition_number == pytest.approx(12.)
    assert result.manipulability == pytest.approx(360.)
    assert result.rank == 6


@pytest.mark.parametrize('diagonal, rank', [
    ([5., 4., 3., 2., 1., 0.], 5),
    ([0.] * 6, 0),
])
def test_rank_deficient_jacobian(diagonal, rank):
    matrix = np.diag(diagonal)
    result = jacobian_metrics(matrix[:3], matrix[3:], 1.)
    np.testing.assert_allclose(result.singular_values, diagonal)
    assert result.rank == rank
    assert result.sigma_min == result.manipulability == 0.
    assert np.isinf(result.condition_number)


@pytest.mark.parametrize('angle', [0., 0.4, np.pi])
def test_geodesic_orientation_error(angle):
    c, s = np.cos(angle), np.sin(angle)
    desired = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    assert orientation_error_angle(desired, np.eye(3)) == pytest.approx(angle)
