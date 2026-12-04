"""Diagnostics for a geometric Jacobian with linear rows before angular rows."""

from typing import NamedTuple

import numpy as np


# Canadarm2 boom joint spacing in meters, used for the diagnostic scaling.
CHARACTERISTIC_LENGTH = 7.11
# The far trial reached 0.057, versus at least 0.228 for other moving trials.
CONDITIONING_POOR_SIGMA = 0.10
CONDITIONING_WARNING_SIGMA = 0.18


def conditioning_color(metrics, poor, warning):
    """Return RGB for the current scaled Jacobian conditioning."""
    if metrics.rank < 6 or metrics.sigma_min < poor:
        return (1.0, 0.25, 0.25)
    if metrics.sigma_min < warning:
        return (1.0, 0.8, 0.15)
    return (0.35, 1.0, 0.45)


class JacobianMetrics(NamedTuple):
    singular_values: np.ndarray
    sigma_min: float
    sigma_max: float
    condition_number: float
    manipulability: float
    rank: int


def scaled_jacobian(Jv, Jw, length=CHARACTERISTIC_LENGTH):
    """Form [Jv / length; Jw] from two equal 3-by-N blocks with N >= 6."""
    if not np.isfinite(length) or length <= 0.0:
        raise ValueError('Characteristic length must be positive and finite')
    if Jv.ndim != 2 or Jv.shape != Jw.shape or Jv.shape[0] != 3 or Jv.shape[1] < 6:
        raise ValueError('Jacobian blocks must have equal shape (3, N) with N >= 6')
    return np.vstack((Jv / length, Jw))


def jacobian_metrics(Jv, Jw, length=CHARACTERISTIC_LENGTH):
    """Compute the SVD diagnostics for a scaled geometric Jacobian."""
    scaled = scaled_jacobian(Jv, Jw, length)
    values = np.linalg.svd(scaled, compute_uv=False)
    largest, smallest = float(values[0]), float(values[-1])
    tolerance = rank_tolerance(scaled, values)
    rank = int(np.count_nonzero(values > tolerance))
    condition = largest / smallest if rank == scaled.shape[0] else np.inf
    return JacobianMetrics(values, smallest, largest, condition, float(np.prod(values)), rank)


def rank_tolerance(matrix, singular_values):
    """Floating-point cutoff for the reported numerical rank."""
    return max(matrix.shape) * np.finfo(singular_values.dtype).eps * singular_values[0]


def orientation_error_angle(desired, actual):
    """Return the shortest rotation angle from the actual to desired frame."""
    relative = desired @ actual.T
    skew = relative - relative.T
    sine = np.linalg.norm([skew[2, 1], skew[0, 2], skew[1, 0]]) / 2.0
    cosine = (np.trace(relative) - 1.0) / 2.0
    return np.arctan2(sine, cosine)
