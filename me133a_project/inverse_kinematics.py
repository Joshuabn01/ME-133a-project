"""Explicit Blending and joint-rate constraints."""

import numpy as np


def blended_inverse(J):
    """Return the Explicit Blending inverse and the task nullspace projector."""
    gamma = 0.8
    U, S, VT = np.linalg.svd(J)
    Sinv = np.zeros((J.shape[1], J.shape[0]))
    for i in range(len(S)):
        if S[i] >= gamma:
            Sinv[i, i] = 1/S[i]
        else:
            Sinv[i, i] = S[i]/gamma**2
    Jinv = VT.T @ Sinv @ U.T
    rank = np.linalg.matrix_rank(J)
    Vnull = VT[rank:]
    N = Vnull.T @ Vnull
    return Jinv, N


def joint_velocity_bounds(q, qdotmax, position_limits, T):
    """Brake outward motion proportionally to the remaining angle to each stop."""
    qmin, qmax = position_limits.T
    lower = np.maximum(-qdotmax, (qmin - q)/T)
    upper = np.minimum( qdotmax, (qmax - q)/T)
    return lower, upper
