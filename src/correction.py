from functools import wraps

from jax import jit as compile_step  # LQR, DDP, and standalone RK4 for the simulator and examples.
import numpy as np

from src.metrics import TrajectoryResult


# Paired solve times in results/correction_speed.json and results/speed_ablation.json.
# Ratios are bypass/enabled. Near-upright ratios use iLQR unless specified.
# compile_step: 1.03× for LQR and DDP; 0.95–0.97× for iLQR, where it is bypassed.


def backtracking(decay=0.5, steps=16):
    # Scheduler: alpha grid for iLQR and DDP.
    # Timed the step policy during the solve. Grid setup occurs once before the solve.
    # 1.04× vs full steps near upright. From hanging, J = 10.54 vs 21.74 at 150 iterations.
    assert 0 < decay < 1, 'Alpha decay must be between 0 and 1'
    return decay ** np.arange(steps)


def invalid_run(x, u, J, dt):
    # Used by the optimizer guards, line search, and animation examples.
    # 0.94× near upright with the same solve outcome.
    for name, values in [('state', x), ('torque', u)]:
        failure = np.flatnonzero(~np.isfinite(values).all(axis=1))
        if failure.size:
            k = int(failure[0])
            return f'Nonfinite {name} at sample {k} (t={k*dt:.3f}s)'
    if not np.isfinite(J): return 'Nonfinite objective'
    return None


def guard_result(optimize):
    # LQR, iLQR, and DDP: isolate invalid optimizer results.
    # 0.90× near upright with the same solve outcome.
    @wraps(optimize)
    def wrapped(self, *args, **kwargs):
        self.damping, self.error = 0., None
        self.repair_eigenvalues = []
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
    # iLQR and DDP: stabilize P_N and P_k in the backward pass.
    # 12.47× near upright, converging in 2 iterations vs reaching the cap of 20.
    if not np.isfinite(P).all(): raise FloatingPointError('Nonfinite value Hessian')
    P = np.asarray(P)
    # Restore symmetry before the next backward step.
    return P/2 + P.T/2 + getattr(controller, 'damping', 0.)*np.eye(P.shape[0])


def direction(d, L):
    # iLQR and DDP: validate backward gains before the line search.
    # 0.98× near upright with the same solve outcome.
    if not (np.isfinite(d).all() and np.isfinite(L).all()):
        raise FloatingPointError('Nonfinite backward gains')
    return {'d': d, 'L': L}


def control_hessian(H, mu, damping=0., repairs=None):
    # iLQR and DDP: regularize H_uu before solving for the gains.
    # Full helper: 1.02× near upright. Scalar eigenvalue shortcut: 1.34× iLQR, 1.08× DDP.
    if not np.isfinite(H).all(): raise FloatingPointError('Nonfinite control Hessian')
    H = np.asarray(H)
    scalar = H.shape == (1, 1)
    if not scalar: H = H/2 + H.T/2
    if damping:
        H = H + damping*np.eye(H.shape[0])
        np.linalg.cholesky(H) # Retry the whole pass if damping is insufficient.
        return H
    e_H = H.item() if scalar else np.linalg.eigvalsh(H).min()
    if e_H <= 0:
        if repairs is not None: repairs.append(float(e_H))
        # Add mu last so large Hessians do not round it away.
        I = np.eye(H.shape[0])
        return (H - e_H*I) + mu*I
    return H


def guard_forward(forward_pass):
    # iLQR and DDP: reject numerical failures at a trial alpha.
    # 0.99× near upright with the same solve outcome.
    @wraps(forward_pass)
    def wrapped(self, *args, **kwargs):
        try:
            with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
                return forward_pass(self, *args, **kwargs)
        except (FloatingPointError, OverflowError, np.linalg.LinAlgError):
            return np.inf
    return wrapped


def trial(scheduler, controller, J, d):
    # Scheduler: check candidate data and allow roundoff at convergence.
    # 0.98× near upright. In the DDP stress test, handling roundoff cuts 20 capped iterations to 2.
    if invalid_run(controller.x, controller.u, J, getattr(controller, 'dt', 0.)):
        return np.inf
    tol = 100*np.finfo(float).eps*max(1., abs(controller.J_bar))
    if 0 < J - controller.J_bar <= tol and np.linalg.norm(d, axis=1).max() <= scheduler.eps_u:
        # Keep the better nominal trajectory when only roundoff remains.
        controller.x, controller.u = controller.x_bar.copy(), controller.u_bar.copy()
        return controller.J_bar
    return J


def retry(iteration, *, confirm_undamped=True):
    # iLQR and DDP: retry with damping and confirm convergence with weaker damping.
    # 1.10× near upright with the same solve outcome. DDP fails from hanging without retries.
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
                        confirm = confirm_undamped and self.scheduler.STAT == 'CONVERGED' and damping > 0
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
    # Animation examples: validate, replay, and print the run status.
    # Replay and validation wrap the solve and sit outside optimizer timing.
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
