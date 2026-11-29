from functools import wraps

import numpy as np

from src.metrics import TrajectoryResult


def backtracking(decay=0.5, steps=16):
    assert 0 < decay < 1, 'Alpha decay must be between 0 and 1'
    return decay ** np.arange(steps)


def invalid_run(x, u, J, dt):
    for name, values in [('state', x), ('torque', u)]:
        failure = np.flatnonzero(~np.isfinite(values).all(axis=1))
        if failure.size:
            k = int(failure[0])
            return f'Nonfinite {name} at sample {k} (t={k*dt:.3f}s)'
    if not np.isfinite(J): return 'Nonfinite objective'
    return None


def guard_result(optimize):
    @wraps(optimize)
    def wrapped(self, *args, **kwargs):
        self.damping, self.error = 0., None
        try:
            with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
                result = optimize(self, *args, **kwargs)
            error = invalid_run(result.x, result.u, result.J, self.dt)
        except (FloatingPointError, OverflowError, np.linalg.LinAlgError) as failure:
            result = TrajectoryResult(np.empty((0, self.n)), np.empty((0, self.m)),
                                      np.inf, 'FAILED', 0, [])
            error = str(failure)
        if error:
            # Report invalid runs before replay or animation.
            result.x, result.u = np.empty((0, self.n)), np.empty((0, self.m))
            result.J, result.Ji = np.inf, []
            result.status, result.error = 'FAILED', error
            print(f'{type(self).__name__} FAILED: {error}')
        return result
    return wrapped


def value_hessian(controller, P):
    if not np.isfinite(P).all(): raise FloatingPointError('Nonfinite value Hessian')
    P = np.asarray(P)
    # Restore symmetry before the next backward step.
    return P/2 + P.T/2 + getattr(controller, 'damping', 0.)*np.eye(P.shape[0])


def direction(d, L):
    if not (np.isfinite(d).all() and np.isfinite(L).all()):
        raise FloatingPointError('Nonfinite backward gains')
    return {'d': d, 'L': L}


def guard_regularization(regularize):
    @wraps(regularize)
    def wrapped(self, H):
        if not np.isfinite(H).all(): raise FloatingPointError('Nonfinite control Hessian')
        H = np.asarray(H)
        H = H/2 + H.T/2
        damping = getattr(self, 'damping', 0.)
        if damping:
            H = H + damping*np.eye(H.shape[0])
            np.linalg.cholesky(H) # Retry the whole pass if damping is insufficient.
            return H
        e_H = np.linalg.eigvalsh(H).min()
        if e_H <= 0:
            # lmbda = self.mu - e_H
            # return H+lmbda*np.eye(H.shape[0])
            # --
            # To avoid singular or indefinite Hessians:
            # Add mu last so large Hessians do not round it away.
            I = np.eye(H.shape[0])
            return (H - e_H*I) + self.mu*I
        return regularize(self, H)
    return wrapped


def guard_forward(forward_pass):
    @wraps(forward_pass)
    def wrapped(self, *args, **kwargs):
        try:
            with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
                return forward_pass(self, *args, **kwargs)
        except (FloatingPointError, OverflowError, np.linalg.LinAlgError):
            return np.inf
    return wrapped


def trial(scheduler, controller, J, d):
    if invalid_run(controller.x, controller.u, J, getattr(controller, 'dt', 0.)):
        return np.inf
    tol = 100*np.finfo(float).eps*max(1., abs(controller.J_bar))
    if 0 < J - controller.J_bar <= tol and np.linalg.norm(d, axis=1).max() <= scheduler.eps_u:
        # Keep the better nominal trajectory when only roundoff remains.
        controller.x, controller.u = controller.x_bar.copy(), controller.u_bar.copy()
        return controller.J_bar
    return J


def retry(iteration):
    @wraps(iteration)
    def wrapped(self, *args, **kwargs):
        error = invalid_run(self.x_bar, self.u_bar, self.J_bar, self.dt)
        log = []
        if error is None:
            for _ in range(10):
                try:
                    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
                        entries, end = iteration(self, *args, **kwargs)
                    log.extend(entries)
                    if self.scheduler.STAT != 'FAILED':
                        damping = getattr(self, 'damping', 0.)
                        confirm = self.scheduler.STAT == 'CONVERGED' and damping > 0
                        if confirm:
                            # Confirm convergence again with weaker damping.
                            self.scheduler.STAT, self.scheduler.END = 'ACCEPTED', False
                            log[-1] = (*log[-1][:-1], 'ACCEPTED')
                            end = False
                        if log[-1][0] >= 0.5 or confirm:
                            self.damping = damping/10 if damping > 1e-6 else 0.
                        self.error = None
                        return log, end
                    error = 'Line search exhausted'
                except (FloatingPointError, OverflowError, np.linalg.LinAlgError) as failure:
                    error = f'Backward pass: {failure}'
                    log.append((np.nan, 0, np.inf, 'BACKWARD_FAILED'))
                self.x, self.u = self.x_bar.copy(), self.u_bar.copy()
                if getattr(self, 'damping', 0.) >= 1e8: break
                self.damping = min(1e8, max(self.mu, 10*getattr(self, 'damping', 0.)))
        self.error = f'{error}; regularization retries exhausted' if log else error
        self.scheduler.STAT, self.scheduler.END = 'FAILED', True
        return log, True
    return wrapped


def run_controller(instance, *inputs, seed=None):
    name = type(instance).__name__
    try:
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            if hasattr(instance, 'scheduler') and len(inputs) == 2:
                if seed is not None: inputs = (*inputs, seed[1])
                else: print(f'{name}: LQR seed unavailable; using zero initial torques.')
            result = instance.optimize(*inputs)
            if result.x.size == 0 or result.u.size == 0:
                if result.error is None: print(f'{name} FAILED: Empty optimizer result')
                return None
            error = invalid_run(result.x, result.u, result.J, instance.dt)
            if error: raise FloatingPointError(error)
            # Replay the planned torques through the nonlinear model.
            instance.u_bar = result.u.copy()
            instance.rollout(inputs[0])
            x = instance.x_bar.copy()
            error = invalid_run(x, result.u, result.J, instance.dt)
            if error: raise FloatingPointError(f'Replay: {error}')
            if result.status in ('OPTIMIZED', 'CONVERGED'):
                print(f'{name} SUCCESS: {result.status}, J={result.J:.6g}')
            else:
                reason = result.error or ('Line search stopped' if result.status == 'FAILED' else 'Iteration limit reached')
                print(f'{name} {result.status}: {reason}; finite run retained, J={result.J:.6g}')
            return x, result.u, instance.dt
    except (FloatingPointError, OverflowError, np.linalg.LinAlgError) as error:
        print(f'{name} FAILED: {error}')
    return None
