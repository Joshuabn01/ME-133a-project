"""Velocity-level inverse kinematics and URDF-bounded integration."""

import numpy as np


def blended_inverse(J, gamma=1.0):
    """Apply Explicit Blending to the singular values of the geometric Jacobian."""
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError('gamma must be finite and positive')
    U, s, Vt = np.linalg.svd(J, full_matrices=False)
    gains = np.empty_like(s)
    for i, sigma in enumerate(s):
        gains[i] = 1.0 / sigma if sigma >= gamma else sigma / gamma**2
    return Vt.T @ np.diag(gains) @ U.T


def integrate_limited(q, velocity, dt, speed_limits, position_limits, speed_scale=1.0):
    """Scale rates uniformly before clipping individual joint positions."""
    magnitude = np.abs(velocity)
    exceeds_limit = magnitude > speed_limits
    scales = np.divide(speed_limits, magnitude, out=np.ones_like(magnitude),
                       where=exceeds_limit)
    proposed = q + dt * speed_scale * min(scales) * velocity
    bounded = np.clip(proposed, *position_limits.T)
    return bounded, (bounded - q) / dt
