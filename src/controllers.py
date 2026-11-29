from abc import ABC, abstractmethod
from dataclasses import dataclass, replace

import jax
import numpy as np

from src.solver import discretize, scan_rollout
from src import correction
from src.metrics import (TrajectoryResult, history_entry, is_positive_definite,
                         quadratic_cost, tracking_error)

# Apply double precision to controller construction and subclass methods
jax.config.update("jax_enable_x64", True)

CONDITIONS = ['finite', 'increased', 'decreased', 'small_delta', 'small_d']


@dataclass(frozen=True)
class ControllerParams:
    Q: np.ndarray
    Q_N: np.ndarray
    R: np.ndarray
    N: int
    dt: float = 0.02
    max_itr: int = 100
    a_decay: float = 0.5
    eps_J: float = 1e-6
    eps_u: float = 1e-6
    mu: float = 1.
    use_corrections: bool = True


class Controller(ABC):
    _compile_step = True

    def __init__(self, model, *, params=None, **kwargs):
        if params is None:
            params = ControllerParams(**kwargs)
        elif kwargs:
            params = replace(params, **kwargs)
        self.params = params
        self.dt, self.N = params.dt, params.N
        # RK4 step F(x_k, u_k) = x_k + dt*(k1 + 2*k2 + 2*k3 + k4)/6.
        self.F = discretize(model.dynamics, self.dt, compiled=self._compile_step)
        self.Q, self.Q_N, self.R = params.Q, params.Q_N, params.R
        self.n, self.m = self.Q.shape[0], self.R.shape[0]
        # Store derivative functions, then evaluate at (x, u).
        # JIT the discrete Jacobians F_x = dF/dx and F_u = dF/du.
        self.Fx = jax.jit(jax.jacfwd(self.F, argnums=0))
        self.Fu = jax.jit(jax.jacfwd(self.F, argnums=1))
        # Bind the fixed cost parameters.
        # Vectorized J = h(x_N) + sum_k g_k, with e_k = x_k - xg.
        # h = e_N^T Q_N e_N/2 and g_k = dt*(e_k^T Q e_k + u_k^T R u_k)/2.
        self.cost = lambda xg, x, u: quadratic_cost(xg, x, u, self.dt, self.Q, self.Q_N, self.R)

        self.x = np.empty((self.N + 1, 4))
        self.x_bar = self.x.copy()
        self.u_bar = np.zeros((self.N, self.m))
        self.u = np.empty_like(self.u_bar)

        self.history = []

        self.assertions()

    def J(self, xg, x, u):
        return self.cost(xg, x, u)

    def tracking_error(self, xg):
        return tracking_error(self.x, xg)

    @abstractmethod
    def backward_pass(self, xg):
        raise NotImplementedError

    @abstractmethod
    def forward_pass(self, x0, xg, *terms):
        raise NotImplementedError

    @abstractmethod
    def optimize(self, x0, xg):
        raise NotImplementedError

    def assertions(self):
        for M in (self.Q, self.Q_N):
            assert is_positive_definite(M, strict=False), f"{M} is not positive semidefinite"
        assert is_positive_definite(self.R), "R must be positive definite"

    def rollout(self, x0):
        # Scan x_bar_{k+1} = F(x_bar_k, u_bar_k) from x_bar_0 = x0.
        x, _ = scan_rollout(self.F, np.asarray(x0, dtype=float), self.u_bar)
        self.x_bar[:] = x

class LQR(Controller):

    @history_entry
    @correction.guard_result
    def optimize(self, x0, xg):
        self.P = self.Q_N.copy()
        terms = self.backward_pass(xg)
        J = self.forward_pass(x0, xg, *terms)
        return TrajectoryResult(
            x=self.x.copy(), u=self.u.copy(), J=J,
            status="OPTIMIZED", iterations=1, Ji=[J]
        )

    def backward_pass(self, xg):
        m = self.R.shape[0]
        K = np.empty((self.N, m, 4))
        # Reuse A = F_x(xg, 0) and B = F_u(xg, 0) at every k.
        Farg = [xg, np.zeros(self.R.shape[0])]
        A, B = jax.device_get((self.Fx(*Farg), self.Fu(*Farg)))
        for k in range(self.N - 1, -1, -1):
            H_uu = self.dt * self.R + B.T @ self.P @ B
            # Store H_xu,k^T = B^T P_{k+1} A for K_k = H_uu,k^-1 H_xu,k^T.
            H_xu = B.T @ self.P @ A
            K[k] = np.linalg.solve(H_uu, H_xu)
            # Overwrite P_{k+1} with P_k once K_k is known.
            self.P = self.dt * self.Q \
                + K[k].T @ (self.dt * self.R) @ K[k] \
                + (A - B @ K[k]).T @ self.P @ (A - B @ K[k])
        return [K]

    def forward_pass(self, x0, xg, K):
        # Zero feedforward gives u_k = -K_k(x_k - xg), then x_{k+1} = F(x_k, u_k).
        x_ref = np.broadcast_to(xg, (self.N, self.n))
        x, u = scan_rollout(self.F, np.asarray(x0, dtype=float), np.zeros_like(self.u), x_ref, K)
        self.x[:], self.u[:] = x, u
        return self.J(xg, self.x, self.u)

class Scheduler:
    def __init__(self, eps_J=1e-6, eps_u=1e-6, decay=0.5):
        self.eps_J = eps_J
        self.eps_u = eps_u
        # Precompute alpha_i = decay**i, starting at alpha_0 = 1.
        self.alphas = correction.backtracking(decay)
        self.i = len(self.alphas)
        self.STAT = 'INIT'
        self.END = False

    def __call__(self, controller, **kwargs):
        self.STAT, self.END = 'INIT', False # Reset each line search.
        self.log = [] # [alpha, cond, J, STAT]
        for i in range(self.i):
            J = controller.forward_pass(self.alphas[i], kwargs['d'], kwargs['L'], kwargs['xg'])
            # Near convergence, a roundoff-sized cost increase can give Delta_J = 0.
            J = correction.trial(self, controller, J, kwargs['d'])
            # Pack the notes' tests for finite J_new and Delta_J = J_bar - J_new.
            # Converge if 0 <= Delta_J <= eps_J and max_k ||d_k|| <= eps_u.
            delta_J = controller.J_bar - J
            res = int("".join("1" if cond else "0" for cond in [
                np.isfinite(J),
                delta_J < 0,
                delta_J > 0,
                0 <= delta_J <= self.eps_J,
                np.linalg.norm(kwargs['d'], axis=1).max() <= self.eps_u
            ]), 2)
            if self.resolve(i, res, controller, J): break
        return self.log, self.END

    def resolve(self, i, res, controller, J):
        # Resolve [finite, increased, decreased, small_delta, small_d]
        self.STAT = 'REJECTED' # Includes equal cost with a large correction.
        if (res & 0b11000) != 0b10000: 
            self.STAT = 'REJECTED'

        elif (res & 0b00100) == 0b00100:
            self.STAT = 'ACCEPTED'

        if i == self.i - 1 and self.STAT == 'REJECTED': 
            self.STAT = 'FAILED'
            self.END = True

        if (res & 0b10011) == 0b10011:
            self.STAT = 'CONVERGED'
            self.END = True

        if self.STAT in ['ACCEPTED', 'CONVERGED']:
            controller.x_bar = controller.x.copy()
            controller.u_bar = controller.u.copy()
            controller.J_bar = J # Keep J callable.
            
        self.log.append((self.alphas[i], res, J, self.STAT))

        return self.STAT in ['ACCEPTED', 'CONVERGED', 'FAILED']

class iLQR(Controller):
    _compile_step = False # The scan and batched Jacobians compile F.

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs) # Fx & Fu are in parent class
        self.Ni = self.params.max_itr # Maximum global iterations
        self.mu = self.params.mu # Target eigenvalue for regularization.
        self.scheduler = Scheduler(self.params.eps_J, self.params.eps_u, decay=self.params.a_decay)
        self._jacobians = jax.jit(jax.vmap(jax.jacfwd(self.F, argnums=(0, 1))))

    @history_entry
    @correction.guard_result
    def optimize(self, x0, xg, initial_u=None):
        # Default proposed control u_bar is zeros (u is initially zeros)
        if initial_u is not None: self.u_bar = np.asarray(initial_u, dtype=float).copy()
        # Find the nominal trajectory given x0 and proposed u_bar
        self.rollout(x0)

        self.x, self.u = self.x_bar.copy(), self.u_bar.copy()
        self.J_bar = self.J(xg, self.x_bar, self.u_bar)
        Ji = [self.J_bar]
        i_total = 0 # Count optimization iterations, not time steps.
        terminated = False

        log = [] # [i, alpha, cond, J, STAT]
        for i in range(self.Ni):
            i_total = i + 1
            trial_log, terminated = self.iteration(x0, xg)
            
            log.extend([(i, *entry) for entry in trial_log]) # Keep all iterations.
            if self.scheduler.STAT in ['ACCEPTED', 'CONVERGED']: 
                Ji.append(self.J_bar)
            if terminated: break
        self.x, self.u = self.x_bar.copy(), self.u_bar.copy()
        # policy.final_gains recomputes L_k = H_uu,k^-1 H_xu,k^T on the final plan for replay.
        return TrajectoryResult(
            x=self.x.copy(), u=self.u.copy(), J=self.J_bar,
            status=self.scheduler.STAT if terminated else 'ITERATION_LIMIT',
            iterations=i_total, Ji=Ji, log=log, error=self.error
        )

    @correction.retry
    def iteration(self, x0, xg):
        # Backward
        terms = { 'x0': x0, 'xg': xg} | self.backward_pass(xg)
        # Forward inside the scheduler
        return self.scheduler(self, **terms)

    def regularize(self, H):
        # With zero retry damping, H_reg = H + (mu - e_H)*I when e_H = lambda_min(H) <= 0.
        # For scalar H, e_H = H[0, 0]. Add mu last to preserve it in floating point.
        # Damped retries use H_reg = (H + H^T)/2 + damping*I.
        return correction.control_hessian(H, self.mu, getattr(self, 'damping', 0.),
                                          getattr(self, 'repair_eigenvalues', None))

    def local_hessians(self, k, A, B):
        H_xx = self.dt * self.Q + A.T @ self.P @ A
        # The notes use H_xu,k = A_k^T P_{k+1} B_k. Store its transpose for the solve.
        H_xu = B.T @ self.P @ A
        H_uu = self.dt * self.R + B.T @ self.P @ B
        return H_xx, H_xu, H_uu

    def backward_pass(self, xg):
        # Terminal values for each backward pass.
        # rho[k] is p_k in the notes. Reuse self.P for P_N, ..., P_0.
        self.rho = np.zeros((self.N + 1, self.n))
        self.rho[self.N] = self.Q_N @ (self.x_bar[self.N] - xg)
        # P_N = Q_N. value_hessian applies (P + P^T)/2 + damping*I here and at each update.
        self.P = correction.value_hessian(self, self.Q_N)
        d, L = np.zeros((self.N, self.m)), np.zeros((self.N, self.m, self.n))
        # Batch A_k = F_x(x_bar_k, u_bar_k) and B_k = F_u(x_bar_k, u_bar_k) with vmap.
        A_all, B_all = jax.device_get(self._jacobians(self.x_bar[:-1], self.u_bar))
        for k in range(self.N - 1, -1, -1):
            A, B = A_all[k], B_all[k]
            q = self.dt * (self.Q @ (self.x_bar[k] - xg))
            r = self.dt * (self.R @ self.u_bar[k])

            h_x = q + A.T @ self.rho[k+1]
            h_u = r + B.T @ self.rho[k+1]
            H_xx, H_xu, H_uu = self.local_hessians(k, A, B)
            
            H_uu = self.regularize(H_uu)
            # Use linear solves for d_k = H_uu,k^-1 h_u,k and L_k = H_uu,k^-1 H_xu,k^T.
            L[k] = np.linalg.solve(H_uu, H_xu)
            d[k] = np.linalg.solve(H_uu, h_u)
            # p_k = h_x,k - H_xu,k d_k and P_k = H_xx,k - H_xu,k L_k.
            self.rho[k] = h_x - H_xu.T @ d[k]
            self.P = H_xx - H_xu.T @ L[k] # Positive gain convention.
            self.P = correction.value_hessian(self, self.P)
        return correction.direction(d, L)

    @correction.guard_forward
    def forward_pass(self, alpha, d, L, xg):
        # u_k^new = u_bar_k - alpha*d_k - L_k(x_k - x_bar_k).
        # Precompute feedforward. The scan applies feedback and steps x_{k+1} = F(x_k, u_k^new).
        u_ff = self.u_bar - alpha*d
        x, u = scan_rollout(self.F, self.x_bar[0], u_ff, self.x_bar[:-1], L)
        self.x[:], self.u[:] = x, u
        return self.J(xg, self.x, self.u) # Evaluate against the goal.


class DDP(iLQR):
    _compile_step = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Nested jacfwd computes F_ab,j = d^2 F_j/(da db) for each next-state component j.
        self.Fxx = jax.jit(jax.jacfwd(self.Fx, argnums=0))
        self.Fuu = jax.jit(jax.jacfwd(self.Fu, argnums=1))
        self.Fxu = jax.jit(jax.jacfwd(self.Fx, argnums=1))
        self._hessians = jax.jit(jax.vmap(self._dynamics_hessians))
        self._hessian_batch = None

    def _dynamics_hessians(self, x, u):
        return self.Fxx(x, u), self.Fxu(x, u), self.Fuu(x, u)

    def backward_pass(self, xg):
        # Batch F_ab,j(x_bar_k, u_bar_k) for all k before the backward recursion.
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
        rho = self.rho[k + 1]
        # Sum dynamics curvature over the next-state components.
        # [1] Multiply rho_j by F_ab,j
        # [2] Sum over j (DDP Correction term in `Derivations.PDF`)
        # einsum evaluates H_ab,k += sum_j p_{k+1,j} F_ab,j for xx, xu, and uu.
        H_xx += np.einsum('j,jab->ab', rho, Fxx)
        H_xu += np.einsum('j,jab->ba', rho, Fxu) # Stored as (m, n).
        H_uu += np.einsum('j,jab->ab', rho, Fuu)
        return H_xx, H_xu, H_uu
