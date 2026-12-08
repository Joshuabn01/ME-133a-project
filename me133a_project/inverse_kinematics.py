"""Velocity-level inverse kinematics and URDF-bounded integration."""

import numpy as np


def blended_inverse(J, gamma=1.0, return_nullspace=False):
    """Apply Explicit Blending and optionally return the exact task-null projector."""
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError('gamma must be finite and positive')
    U, s, Vt = np.linalg.svd(J, full_matrices=return_nullspace)
    gains = np.empty_like(s)
    for i, sigma in enumerate(s):
        gains[i] = 1.0 / sigma if sigma >= gamma else sigma / gamma**2
    inverse = (Vt[:len(s)].T * gains) @ U[:, :len(s)].T
    if not return_nullspace:
        return inverse
    rank = np.count_nonzero(s > max(J.shape) * np.finfo(s.dtype).eps * s.max(initial=0.))
    null = Vt[rank:]
    return inverse, null.T @ null


def joint_velocity_bounds(q, speed_limits, position_limits, horizon):
    """Brake outward motion proportionally to the remaining angle to each stop."""
    lower, upper = position_limits.T
    return np.maximum(-speed_limits, (lower - q) / horizon), np.minimum(
        speed_limits, (upper - q) / horizon)


def constrained_rates(preferred, lower, upper, nullspace, clearance_rows, clearance_rates):
    """Project blended rates onto joint bounds and linearized clearance constraints."""
    identity = np.eye(len(preferred))
    A = np.vstack((identity, -identity, clearance_rows))
    b = np.r_[lower, -upper, clearance_rates]
    if np.all(A @ preferred >= b):
        return preferred

    # Task-null motion costs less than task-changing motion in the projection.
    # Finger travel is commanded separately and is only reduced if necessary.
    mobility = identity.copy()
    mobility[:-1, :-1] += 20. * nullspace
    mobility[-1, -1] = .1
    directions = A @ mobility
    norms = np.einsum('ij,ij->i', A, directions)
    rates = preferred.copy()
    multipliers = np.zeros(len(b))
    # Dual coordinate descent for the nearest feasible rate in the chosen metric.
    for _ in range(12):
        active = np.flatnonzero((multipliers > 0.) | (A @ rates < b - 1e-10))
        largest_step = 0.
        for i in active:
            if norms[i] < 1e-15:
                continue
            step = max(-multipliers[i], (b[i] - A[i] @ rates) / norms[i])
            rates += step * directions[i]
            multipliers[i] += step
            largest_step = max(largest_step, abs(step))
        if largest_step < 1e-11:
            break

    rates = np.clip(rates, lower, upper)
    # Zero rates are feasible. After a finite projection, shrink any residual
    # clearance violation toward zero before the nonlinear swept-path check.
    approach = clearance_rows @ rates
    blocked = approach < clearance_rates - 1e-8
    if np.any(blocked):
        rates *= min(clearance_rates[blocked] / approach[blocked])
    return rates


def integrate_limited(q, velocity, dt, speed_limits, position_limits, speed_scale=1.0):
    """Integrate uniformly scaled rates limited by the remaining joint travel."""
    q = np.asarray(q)
    magnitude = np.abs(velocity)
    exceeds_limit = magnitude > speed_limits
    scales = np.divide(speed_limits, magnitude, out=np.ones_like(magnitude),
                       where=exceeds_limit)
    rate = np.clip(speed_scale * min(scales) * velocity,
                   *((position_limits - q[:, None]) / dt).T)
    bounded = q + dt * rate
    return bounded, (bounded - q) / dt
