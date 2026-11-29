from dataclasses import dataclass
from datetime import datetime
from functools import wraps
from time import time

import numpy as np


@dataclass
class TrajectoryResult:
    x: np.ndarray            # (N+1, 4)
    u: np.ndarray            # (N, m)
    J: float
    status: str
    iterations: int
    Ji: list[float]
    error: str | None = None
    optim_time: float = 0.0
    log_time: str | None = None
    log: list[tuple] | None = None


def history_entry(optimize):
    # Time and log each optimization.
    @wraps(optimize)
    def wrapped(self, *args, **kwargs):
        t_i = time()
        entry = optimize(self, *args, **kwargs)
        entry.optim_time = time() - t_i
        entry.log_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.history.append(entry)
        return entry
    return wrapped


def is_positive_definite(A, strict=True):
    A = np.asarray(A, dtype=float)
    assert A.ndim == 2 and A.shape[0] == A.shape[1], "A must be square"
    assert np.allclose(A, A.T), "A must be symmetric"
    eigenvalues = np.linalg.eigvalsh(A)
    # Allow roundoff at zero eigenvalues.
    tol = A.shape[0] * np.finfo(float).eps * np.max(np.abs(eigenvalues))
    return bool(eigenvalues[0] > 0 if strict else eigenvalues[0] >= -tol)

def tracking_error(x, xg):
    # x=[q1, q2, dq1, dq2] against xg
    # Values in rad, rad/s.
    e = x - xg
    # Wrap angle errors to [-pi, pi) for (q1, q2)
    # e_q = [(e_q+pi) % (2pi) - pi]
    e[:, :2] = (e[:, :2] + np.pi) % (2 * np.pi) - np.pi
    return {
        'tracking_error': e,
        'final_error': e[-1].copy(),
        'rmse': np.sqrt(np.mean(e**2, axis=0)),
        'max_error': np.max(np.abs(e), axis=0),
    }


def running_quadratic(e, u, dt, Q, R):
    # One quadratic per sample, including the last torque.
    g = dt/2 * (np.sum((e[:-1] @ Q) * e[:-1], axis=1)
                + np.sum((u @ R) * u, axis=1))
    return np.sum(g)

def terminal_quadratic(e, Q_N):
    eN = e[-1]
    return 0.5 * (eN @ Q_N @ eN)

def quadratic_cost(xg, x, u, dt, Q, Q_N, R):
    e = x - xg
    return running_quadratic(e, u, dt, Q, R) + terminal_quadratic(e, Q_N)
