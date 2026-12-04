"""Velocity-level inverse kinematics and URDF-bounded integration."""

import numpy as np


def pseudoinverse_velocity(Jv, Jw, twist):
    """Use the original geometric Jacobian and NumPy's SVD rank cutoff."""
    return np.linalg.pinv(np.vstack((Jv, Jw))) @ twist


def integrate_limited(q, velocity, dt, speed_limits, position_limits, speed_scale=1.0):
    """Scale rates uniformly before clipping individual joint positions."""
    magnitude = np.abs(velocity)
    exceeds_limit = magnitude > speed_limits
    scales = np.divide(speed_limits, magnitude, out=np.ones_like(magnitude),
                       where=exceeds_limit)
    proposed = q + dt * speed_scale * min(scales) * velocity
    bounded = np.clip(proposed, *position_limits.T)
    return bounded, (bounded - q) / dt, bool(np.any(exceeds_limit)), bool(np.any(proposed != bounded))
