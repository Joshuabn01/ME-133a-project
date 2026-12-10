"""Diagnostics for a geometric Jacobian with linear rows before angular rows."""

from typing import NamedTuple

import numpy as np


# Canadarm2 boom joint spacing in meters, used for the diagnostic scaling.
CHARACTERISTIC_LENGTH = 7.11
# Color thresholds for the scaled Jacobian in the live display.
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
    sigma_min: float
    condition_number: float
    manipulability: float
    rank: int


def jacobian_metrics(arm_jacobian):
    """Compute the SVD diagnostics for a scaled geometric Jacobian."""
    scaled = np.vstack((arm_jacobian[:3] / CHARACTERISTIC_LENGTH, arm_jacobian[3:]))
    values = np.linalg.svd(scaled, compute_uv=False)
    largest, smallest = float(values[0]), float(values[-1])
    tolerance = max(scaled.shape) * np.finfo(values.dtype).eps * largest
    rank = int(np.count_nonzero(values > tolerance))
    condition = largest / smallest if rank == scaled.shape[0] else np.inf
    return JacobianMetrics(smallest, condition, float(np.prod(values)), rank)


def orientation_error_angle(desired, actual):
    """Return the shortest rotation angle from the actual to desired frame."""
    relative = desired @ actual.T
    skew = relative - relative.T
    sine = np.linalg.norm([skew[2, 1], skew[0, 2], skew[1, 0]]) / 2.0
    cosine = (np.trace(relative) - 1.0) / 2.0
    return np.arctan2(sine, cosine)
