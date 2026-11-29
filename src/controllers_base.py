import jax
import numpy as np

from src.controllers import Controller, ControllerParams, LQR as _LQR
from src.metrics import TrajectoryResult, history_entry
from src.solver import scan_rollout

__all__ = ['ControllerParams', 'LQR', 'Scheduler', 'iLQR', 'DDP']


class LQR(_LQR):
    # The Riccati recursion and rollout are shared with LQR.
    _compile_step = False
    uses_corrections = False

    @history_entry
    def optimize(self, x0, xg):
        self.P = self.Q_N.copy()
        K, = self.backward_pass(xg)
        J = self.forward_pass(x0, xg, K)
        error = None if np.isfinite(J) else 'Nonfinite LQR objective'
        return TrajectoryResult(self.x.copy(), self.u.copy(), J,
                                'FAILED' if error else 'OPTIMIZED', 1, [J], error=error)


class Scheduler:
    def __init__(self, eps_J=1e-6, eps_u=1e-6, decay=0.5):
        assert 0 < decay < 1, 'Alpha decay must be between 0 and 1'
        self.eps_J, self.eps_u = eps_J, eps_u
        self.alphas = decay ** np.arange(16)
        self.i = len(self.alphas)
        self.STAT, self.END = 'INIT', False

    def __call__(self, controller, *, xg, d, L):
        self.STAT, self.END = 'INIT', False
        self.log = []
        small_d = np.linalg.norm(d, axis=1).max() <= self.eps_u
        for i, alpha in enumerate(self.alphas):
            J = controller.forward_pass(alpha, d, L, xg)
            delta_J = controller.J_bar - J
            finite = np.isfinite(J)
            accepted = finite and delta_J > 0
            small_delta = 0 <= delta_J <= self.eps_J
            if accepted:
                controller.x_bar, controller.u_bar = controller.x.copy(), controller.u.copy()
                controller.J_bar = J
            if finite and small_delta and small_d:
                self.STAT, self.END = 'CONVERGED', True
            elif accepted:
                self.STAT = 'ACCEPTED'
            elif i == self.i - 1:
                self.STAT, self.END = 'FAILED', True
            else:
                self.STAT = 'REJECTED'
            flags = (finite, delta_J < 0, delta_J > 0, small_delta, small_d)
            res = sum(int(flag) << bit for bit, flag in enumerate(reversed(flags)))
            self.log.append((alpha, res, J, self.STAT))
            if self.STAT != 'REJECTED': break
        return self.log, self.END


class iLQR(Controller):
    _compile_step = False
    uses_corrections = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.Ni, self.mu = self.params.max_itr, self.params.mu
        self.scheduler = Scheduler(self.params.eps_J, self.params.eps_u, self.params.a_decay)
        self._jacobians = jax.jit(jax.vmap(jax.jacfwd(self.F, argnums=(0, 1))))
        self.repair_eigenvalues = []
        self.final_terms = None

    @history_entry
    def optimize(self, x0, xg, initial_u=None):
        self.repair_eigenvalues, self.final_terms = [], None
        self.u_bar = np.zeros((self.N, self.m)) if initial_u is None else np.asarray(initial_u, dtype=float).copy()
        self.rollout(x0)
        self.J_bar = self.J(xg, self.x_bar, self.u_bar)
        Ji, log = [self.J_bar], []
        iterations, status, error = 0, 'ITERATION_LIMIT', None
        try:
            for iterations in range(1, self.Ni + 1):
                failure = 'BACKWARD_FAILED'
                terms = self.backward_pass(xg)
                failure = 'FORWARD_FAILED'
                trials, end = self.scheduler(self, xg=xg, **terms)
                log.extend((iterations - 1, *row) for row in trials)
                if self.scheduler.STAT in ('ACCEPTED', 'CONVERGED'):
                    Ji.append(self.J_bar)
                if end:
                    status = self.scheduler.STAT
                    error = 'Line search exhausted' if status == 'FAILED' else None
                    break

            # Recompute L_k about the accepted trajectory on convergence.
            if status == 'CONVERGED':
                failure = 'BACKWARD_FAILED'
                self.final_terms = self.backward_pass(xg)
        except (FloatingPointError, OverflowError, np.linalg.LinAlgError) as exc:
            # End the solve and retain the last accepted trajectory.
            status, error = 'FAILED', str(exc)
            log.append((iterations - 1, np.nan, 0, np.inf, failure))
        self.x, self.u = self.x_bar.copy(), self.u_bar.copy()
        return TrajectoryResult(self.x.copy(), self.u.copy(), self.J_bar, status, iterations, Ji,
                                error=error, log=log)

    def regularize(self, H):
        # H_uu + (mu - lambda_min(H_uu))*I if H_uu is not positive definite.
        e_H = np.linalg.eigvalsh(H).min()
        if e_H <= 0:
            self.repair_eigenvalues.append(float(e_H))
            return H + (self.mu - e_H)*np.eye(H.shape[0])
        return H

    def local_hessians(self, k, A, B):
        H_xx = self.dt * self.Q + A.T @ self.P @ A
        H_xu = A.T @ self.P @ B
        H_uu = self.dt * self.R + B.T @ self.P @ B
        return H_xx, H_xu, H_uu

    def backward_pass(self, xg):
        self.rho = np.zeros((self.N + 1, self.n))
        self.rho[-1] = self.Q_N @ (self.x_bar[-1] - xg)
        self.P = self.Q_N.copy()
        d, L = np.zeros((self.N, self.m)), np.zeros((self.N, self.m, self.n))
        A_all, B_all = jax.device_get(self._jacobians(self.x_bar[:-1], self.u_bar))
        for k in range(self.N - 1, -1, -1):
            A, B = A_all[k], B_all[k]
            q = self.dt * (self.Q @ (self.x_bar[k] - xg))
            r = self.dt * (self.R @ self.u_bar[k])
            h_x = q + A.T @ self.rho[k+1]
            h_u = r + B.T @ self.rho[k+1]
            H_xx, H_xu, H_uu = self.local_hessians(k, A, B)
            H_uu = self.regularize(H_uu)
            d[k] = np.linalg.solve(H_uu, h_u)
            L[k] = np.linalg.solve(H_uu, H_xu.T)
            self.rho[k] = h_x - H_xu @ d[k]
            self.P = H_xx - H_xu @ L[k]
        return {'d': d, 'L': L}

    def forward_pass(self, alpha, d, L, xg):
        # u_k^new = u_bar_k - alpha*d_k - L_k(x_k - x_bar_k).
        x, u = scan_rollout(self.F, self.x_bar[0], self.u_bar - alpha*d, self.x_bar[:-1], L)
        self.x[:], self.u[:] = x, u
        return self.J(xg, self.x, self.u)


class DDP(iLQR):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.Fxx = jax.jit(jax.jacfwd(self.Fx, argnums=0))
        self.Fxu = jax.jit(jax.jacfwd(self.Fx, argnums=1))
        self.Fuu = jax.jit(jax.jacfwd(self.Fu, argnums=1))
        self._hessians = jax.jit(jax.vmap(self._dynamics_hessians))
        self._hessian_batch = None

    def _dynamics_hessians(self, x, u):
        return self.Fxx(x, u), self.Fxu(x, u), self.Fuu(x, u)

    def backward_pass(self, xg):
        self._hessian_batch = jax.device_get(self._hessians(self.x_bar[:-1], self.u_bar))
        try:
            return super().backward_pass(xg)
        finally:
            self._hessian_batch = None

    def local_hessians(self, k, A, B):
        H_xx, H_xu, H_uu = super().local_hessians(k, A, B)
        if self._hessian_batch is None:
            Fxx, Fxu, Fuu = self._dynamics_hessians(self.x_bar[k], self.u_bar[k])
        else:
            Fxx, Fxu, Fuu = (H[k] for H in self._hessian_batch)
        # H_ab,k += sum_j rho[k+1,j] * F_ab,j.
        rho = self.rho[k+1]
        H_xx += np.einsum('j,jab->ab', rho, Fxx)
        H_xu += np.einsum('j,jab->ab', rho, Fxu)
        H_uu += np.einsum('j,jab->ab', rho, Fuu)
        return H_xx, H_xu, H_uu
