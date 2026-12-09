"""Explicit Blending and joint-rate constraints."""

import numpy as np


def blended_inverse(J):
    """Return the Explicit Blending inverse and the task nullspace projector."""
    gamma = 0.8
    U, s, Vt = np.linalg.svd(J)
    gains = np.empty_like(s)
    for i, sigma in enumerate(s):
        gains[i] = 1.0 / sigma if sigma >= gamma else sigma / gamma**2
    inverse = (Vt[:len(s)].T * gains) @ U[:, :len(s)].T
    rank = np.count_nonzero(s > max(J.shape) * np.finfo(s.dtype).eps * s[0])
    null = Vt[rank:]
    return inverse, null.T @ null


def joint_velocity_bounds(q, speed_limits, position_limits, horizon):
    """Brake outward motion proportionally to the remaining angle to each stop."""
    lower, upper = position_limits.T
    return np.maximum(-speed_limits, (lower - q) / horizon), np.minimum(
        speed_limits, (upper - q) / horizon)
