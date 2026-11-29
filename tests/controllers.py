import unittest
from contextlib import redirect_stdout
from datetime import datetime
from io import StringIO
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from src.controllers import ControllerParams, LQR, iLQR, DDP, Scheduler
from src import controllers_base, correction, solver
from src.metrics import TrajectoryResult, quadratic_cost, is_positive_definite
from src.model import PendubotModel
from src.policy import final_gains
from src.simulator import animate
from tests.animation import run_controller, x_example_controllers


class TestControllers(unittest.TestCase):
    def setUp(self):
        self.model = PendubotModel()
        self.params = dict(model=self.model, Q=np.eye(4), Q_N=10*np.eye(4),
                           R=np.eye(1), N=20, dt=0.02)
        self.xg = np.array([np.pi, 0., 0., 0.])
        self.x0 = self.xg + np.array([0.01, 0., 0., 0.])

    def test_shared_controller_params(self):
        params = ControllerParams(np.eye(4), 2*np.eye(4), np.eye(1), N=3, dt=0.03,
                                  max_itr=0, a_decay=0.25, eps_J=1e-4, eps_u=1e-3, mu=0.5)
        for cls in (LQR, iLQR, DDP):
            C = cls(self.model, params=params)
            self.assertIs(C.params, params)
            self.assertEqual((C.N, C.dt), (3, 0.03))
            if isinstance(C, iLQR):
                self.assertEqual((C.Ni, C.mu), (0, 0.5))
                self.assertEqual((C.scheduler.eps_J, C.scheduler.eps_u), (1e-4, 1e-3))
                self.assertEqual(C.scheduler.alphas[1], 0.25)

        seed = np.full((3, 1), 0.1)
        with redirect_stdout(StringIO()):
            runs = x_example_controllers(self.model, params=params, initial_u=seed)
        for name in ('iLQR', 'DDP'):
            x, u, dt = runs[name]
            self.assertEqual((x.shape, dt), ((4, 4), params.dt))
            np.testing.assert_array_equal(u, seed)

    def test_lqr_result(self):
        C = LQR(**self.params)
        C.rollout(self.x0)
        J_open = C.J(self.xg, C.x_bar, C.u_bar)
        result = C.optimize(self.x0, self.xg)
        self.assertTrue(np.isfinite(result.J) and result.J < J_open)
        self.assertEqual(result.x.shape, (21, 4))
        self.assertEqual(result.u.shape, (20, 1))
        self.assertEqual(result.status, 'OPTIMIZED')
        self.assertIs(C.history[-1], result)
        self.assertGreaterEqual(result.optim_time, 0.)
        datetime.strptime(result.log_time, '%Y%m%d_%H%M%S')
        self.assertFalse(np.shares_memory(result.x, C.x))
        self.assertEqual(C.Fx(self.xg, np.zeros(1)).dtype, np.float64)
        self.assertEqual(C.Fu(self.xg, np.zeros(1)).shape, (4, 1))

    def test_base_controllers(self):
        seed = np.zeros((self.params['N'], 1))
        with patch.object(correction, 'invalid_run', side_effect=AssertionError('Used a correction')), \
             patch.object(correction, 'control_hessian', side_effect=AssertionError('Used a correction')), \
             patch.object(solver, 'compile_step', side_effect=AssertionError('Used a correction')):
            for cls in (controllers_base.LQR, controllers_base.iLQR, controllers_base.DDP):
                with self.subTest(cls=cls.__name__):
                    C = cls(**self.params)
                    C.rollout(self.x0)
                    J_open = C.J(self.xg, C.x_bar, C.u_bar)
                    args = () if cls is controllers_base.LQR else (seed,)
                    result = C.optimize(self.x0, self.xg, *args)
                    self.assertTrue(np.isfinite(result.J) and result.J < J_open)
                    self.assertTrue((np.diff(result.Ji) <= 0).all())
                    self.assertIs(C.history[-1], result)
                    C.u_bar = result.u.copy()
                    C.rollout(self.x0)
                    np.testing.assert_allclose(C.x_bar, result.x, rtol=0., atol=1e-10)

    def test_base_final_gains_does_not_retry(self):
        C = controllers_base.iLQR(**self.params)
        plan = SimpleNamespace(x=C.x_bar, u=C.u_bar)
        with patch.object(C, 'backward_pass', side_effect=np.linalg.LinAlgError) as backward:
            with self.assertRaises(np.linalg.LinAlgError):
                final_gains(C, plan, self.xg)
            backward.assert_called_once_with(self.xg)

    def test_base_scheduler_uses_strict_cost_decrease(self):
        scheduler = controllers_base.Scheduler()
        C = SimpleNamespace(J_bar=10., x=np.ones((2, 4)), u=np.ones((1, 1)),
                            x_bar=np.zeros((2, 4)), u_bar=np.zeros((1, 1)))
        for J, status in ((np.nextafter(10., np.inf), 'FAILED'), (10., 'CONVERGED')):
            C.forward_pass = lambda *args: J
            scheduler(C, xg=self.xg, d=np.zeros((1, 1)), L=np.zeros((1, 1, 4)))
            self.assertEqual(scheduler.STAT, status)
            np.testing.assert_array_equal(C.x_bar, np.zeros((2, 4)))
            self.assertEqual(C.J_bar, 10.)

    def test_lqr_invalid_run(self):
        params = self.params | dict(Q=np.diag([10., 10., 1., 1.]),
                                   Q_N=100*np.eye(4), R=np.array([[0.1]]), N=250)
        C = LQR(**params)
        output = StringIO()
        with redirect_stdout(output), np.errstate(over='ignore', invalid='ignore'):
            result = C.optimize(self.xg + np.array([-np.pi/4, 0., 0., 0.]), self.xg)
        self.assertEqual(result.status, 'FAILED')
        self.assertIn('Nonfinite state at sample', result.error)
        self.assertIn('LQR FAILED:', output.getvalue())
        self.assertEqual(result.x.shape, (0, 4))
        self.assertEqual(result.u.shape, (0, 1))
        self.assertIs(C.history[-1], result)

    def test_invalid_optimizer_exception(self):
        C = LQR(**self.params)
        with redirect_stdout(StringIO()), patch.object(C, 'backward_pass', side_effect=np.linalg.LinAlgError('Singular matrix')):
            result = C.optimize(self.x0, self.xg)
        self.assertEqual(result.status, 'FAILED')
        self.assertEqual(result.error, 'Singular matrix')
        self.assertEqual(result.x.shape, (0, 4))
        self.assertEqual(len(C.history), 1)

    def test_feedback_rollout_replay(self):
        C = LQR(**(self.params | dict(N=300)))
        result = C.optimize(self.x0, self.xg)
        self.assertEqual(result.status, 'OPTIMIZED')
        C.u_bar = result.u.copy()
        C.rollout(self.x0)
        np.testing.assert_allclose(C.x_bar, result.x, rtol=0., atol=1e-10)

    def test_quadratic_cost(self):
        x = np.arange(24, dtype=float).reshape(6, 4) / 10
        u = np.array([[0.], [0.], [0.], [0.], [3.]])
        Q, Q_N, R = np.diag([1., 2., 3., 4.]), 2*np.eye(4), np.eye(1)
        expected = 0.5*x[-1] @ Q_N @ x[-1]
        for k in range(5):
            expected += 0.05*(x[k] @ Q @ x[k] + u[k] @ R @ u[k])
        self.assertAlmostEqual(quadratic_cost(np.zeros(4), x, u, 0.1, Q, Q_N, R), expected)

    def test_positive_definite(self):
        B = np.random.default_rng(0).normal(size=(4, 2))
        self.assertTrue(is_positive_definite(B @ B.T, strict=False))
        self.assertTrue(is_positive_definite(1e-100*np.eye(4)))
        self.assertFalse(is_positive_definite(np.zeros((4, 4))))
        self.assertFalse(is_positive_definite(np.diag([1., 1., 1., -1e-8]), strict=False))
        with self.assertRaises(AssertionError):
            is_positive_definite(np.array([[1., 1.], [0., 1.]]))

    def test_initial_rollout(self):
        C = iLQR(max_itr=0, **self.params)
        initial_u = np.full((20, 1), 0.1)
        result = C.optimize(self.x0, self.xg, initial_u)
        np.testing.assert_array_equal(result.u, initial_u)
        np.testing.assert_allclose(result.x[1], C.F(self.x0, initial_u[0]), rtol=1e-12)
        self.assertAlmostEqual(result.J, C.J(self.xg, result.x, result.u))
        self.assertTrue(callable(C.J))
        self.assertEqual(result.iterations, 0)
        self.assertIs(C.history[-1], result)
        self.assertFalse(np.shares_memory(C.u_bar, initial_u))

    def test_ilqr_step_compilation(self):
        params = self.params | dict(max_itr=2)
        seed = np.zeros((params['N'], 1))
        result = iLQR(**params).optimize(self.x0, self.xg, seed)
        with patch.object(iLQR, '_compile_step', True):
            compiled = iLQR(**params).optimize(self.x0, self.xg, seed)
        self.assertEqual((result.status, result.Ji), (compiled.status, compiled.Ji))
        np.testing.assert_array_equal(result.x, compiled.x)
        np.testing.assert_array_equal(result.u, compiled.u)

    def test_scheduler(self):
        scheduler = Scheduler()
        cases = [(np.nan, 1., 'FAILED'), (10., 1., 'FAILED'),
                 (9., 1., 'ACCEPTED'), (10., 0., 'CONVERGED'),
                 (9., 1., 'ACCEPTED')]
        for J, d, status in cases:
            with self.subTest(J=J, d=d):
                C = SimpleNamespace(J_bar=10., x=np.ones((3, 4)), u=np.ones((2, 1)),
                                    x_bar=np.zeros((3, 4)), u_bar=np.zeros((2, 1)))
                C.forward_pass = lambda *args: J
                log, end = scheduler(C, xg=self.xg, d=np.full((2, 1), d), L=np.zeros((2, 1, 4)))
                self.assertEqual(scheduler.STAT, status)
                self.assertEqual(end, status in ('FAILED', 'CONVERGED'))
                self.assertEqual(len(log), scheduler.i if status == 'FAILED' else 1)
                np.testing.assert_array_equal(C.x_bar, np.zeros((3, 4)) if status == 'FAILED' else C.x)
                self.assertEqual(C.J_bar, 10. if status == 'FAILED' else J)

    def test_regularization(self):
        C = iLQR(mu=0.5, **self.params)
        H = C.regularize(np.diag([-2., 1.]))
        self.assertAlmostEqual(np.linalg.eigvalsh(H)[0], 0.5)
        H = C.regularize(np.array([[-1e20]]))
        self.assertAlmostEqual(H[0, 0], 0.5)

    def test_backtracking(self):
        C = iLQR(**self.params)
        np.testing.assert_array_equal(C.scheduler.alphas, 0.5**np.arange(16))
        self.assertLess(C.scheduler.alphas[-1], 0.001)

    def test_hessian_symmetry(self):
        C = iLQR(**self.params)
        P = np.array([[1., 0.1], [0.1 + 1e-12, 2.]])
        H = correction.value_hessian(C, P)
        np.testing.assert_array_equal(H, H.T)
        with np.errstate(over='raise'):
            self.assertTrue(np.isfinite(correction.value_hessian(C, 1e308*np.eye(2))).all())
        with self.assertRaises(FloatingPointError):
            correction.value_hessian(C, P*np.nan)
        with self.assertRaises(FloatingPointError):
            correction.direction(np.full((20, 1), np.nan), np.zeros((20, 1, 4)))

    def test_scheduler_roundoff(self):
        scheduler = Scheduler()
        C = SimpleNamespace(J_bar=10., x=np.ones((3, 4)), u=np.ones((2, 1)),
                            x_bar=np.zeros((3, 4)), u_bar=np.zeros((2, 1)))
        for J, status in [(np.nextafter(10., np.inf), 'CONVERGED'), (10. + 1e-8, 'FAILED')]:
            C.forward_pass = lambda *args: J
            scheduler(C, xg=self.xg, d=np.zeros((2, 1)), L=np.zeros((2, 1, 4)))
            self.assertEqual(scheduler.STAT, status)
            self.assertEqual(C.J_bar, 10.)
            np.testing.assert_array_equal(C.x_bar, np.zeros((3, 4)))
        C.x[:] = np.nan
        C.forward_pass = lambda *args: 9.
        scheduler(C, xg=self.xg, d=np.zeros((2, 1)), L=np.zeros((2, 1, 4)))
        self.assertEqual(scheduler.STAT, 'FAILED')

    def test_forward_exception_backtracking(self):
        C = iLQR(**self.params)
        C.rollout(self.x0)
        C.J_bar = C.J(self.xg, C.x_bar, C.u_bar)
        for failure in [FloatingPointError, OverflowError, np.linalg.LinAlgError]:
            with self.subTest(failure=failure):
                C.x, C.u = C.x_bar.copy(), C.u_bar.copy()
                with patch('src.controllers.scan_rollout', side_effect=[failure('Invalid trial'),
                                                                       (C.x_bar, C.u_bar)]):
                    log, end = C.scheduler(C, xg=self.xg, d=np.zeros((20, 1)), L=np.zeros((20, 1, 4)))
                self.assertTrue(end)
                self.assertEqual(len(log), 2)
                self.assertEqual(log[0][-1], 'REJECTED')
                self.assertEqual(log[1][0], 0.5)
                self.assertEqual(C.scheduler.STAT, 'CONVERGED')

    def test_backward_retry(self):
        for recover in [True, False]:
            with self.subTest(recover=recover):
                C = SimpleNamespace(mu=1., damping=0., dt=0.02, J_bar=10., calls=0,
                                    x_bar=np.zeros((3, 4)), u_bar=np.zeros((2, 1)),
                                    scheduler=Scheduler())

                @correction.retry
                def iteration(C):
                    C.calls += 1
                    if C.calls == 1 or not recover:
                        C.x, C.u = np.full((3, 4), np.nan), np.full((2, 1), np.nan)
                        raise FloatingPointError('Nonfinite control Hessian')
                    self.assertGreater(C.damping, 0.)
                    np.testing.assert_array_equal(C.x, C.x_bar)
                    C.scheduler.STAT = 'ACCEPTED'
                    return [(1., 0b10100, 9., 'ACCEPTED')], False

                log, end = iteration(C)
                self.assertEqual(end, not recover)
                self.assertLessEqual(C.calls, 10)
                self.assertLessEqual(C.damping, 1e8)
                self.assertEqual(C.scheduler.STAT, 'ACCEPTED' if recover else 'FAILED')
                self.assertTrue(np.isfinite(C.x).all() and np.isfinite(C.u).all())
                if not recover: self.assertIn('retries exhausted', C.error)

    def test_damped_convergence(self):
        C = SimpleNamespace(mu=1., damping=10., dt=0.02, J_bar=10.,
                            x_bar=np.zeros((3, 4)), u_bar=np.zeros((2, 1)), scheduler=Scheduler())

        @correction.retry
        def iteration(C):
            C.scheduler.STAT = 'CONVERGED'
            return [(1., 0b10011, 10., 'CONVERGED')], True

        log, end = iteration(C)
        self.assertFalse(end)
        self.assertEqual(C.scheduler.STAT, 'ACCEPTED')
        self.assertLess(C.damping, 10.)

    def test_jax_speed(self):
        f = self.model.dynamics
        f_jit = jax.jit(f)
        x, u = self.x0, np.array([0.1])
        # Warm compilation before timing.
        np.testing.assert_allclose(f_jit(x, u).block_until_ready(), f(x, u), rtol=1e-12)

        def elapsed(f):
            times = []
            for _ in range(3):
                t_i = perf_counter()
                for _ in range(10):
                    f(x, u).block_until_ready()
                times.append(perf_counter() - t_i)
            return np.median(times)

        eager_time, jit_time = elapsed(f), elapsed(f_jit)
        self.assertLess(jit_time, eager_time)
        print(f'JAX: {eager_time / jit_time:.1f}x faster after compilation')

    def test_ilqr_optimization(self):
        C = iLQR(**self.params)
        result = C.optimize(self.x0, self.xg)
        self.assertTrue(np.isfinite(result.J))
        self.assertEqual(result.x.shape, (21, 4))
        self.assertEqual(result.status, 'CONVERGED')
        self.assertLess(result.J, result.Ji[0])
        self.assertTrue(np.all(np.diff(result.Ji) <= 0))
        self.assertAlmostEqual(result.J, C.J(self.xg, result.x, result.u))
        self.assertEqual(result.iterations, len({row[0] for row in result.log}))

    def test_ilqr_backward_pass(self):
        C = iLQR(**self.params)
        C.rollout(self.xg)
        first = C.backward_pass(self.xg)
        second = C.backward_pass(self.xg)
        lqr = LQR(**self.params)
        lqr.P = lqr.Q_N.copy()
        K, = lqr.backward_pass(self.xg)
        self.assertEqual(C.rho.shape, (21, 4))
        self.assertEqual(first['L'].shape, (20, 1, 4))
        np.testing.assert_allclose(first['L'], K, rtol=1e-10, atol=1e-12)
        np.testing.assert_array_equal(first['L'], second['L'])
        np.testing.assert_array_equal(first['d'], second['d'])

    def test_ilqr_feedforward_sign(self):
        C = iLQR(max_itr=0, **self.params)
        C.rollout(self.x0)
        J = C.forward_pass(1., np.ones((20, 1)), np.zeros((20, 1, 4)), self.xg)
        np.testing.assert_array_equal(C.u, -np.ones((20, 1)))
        self.assertAlmostEqual(J, C.J(self.xg, C.x, C.u))

    def test_ddp_hessians(self):
        C = DDP(**self.params)
        x, u = np.array([0.4, -0.3, 0.2, -0.1]), np.array([0.7])
        C.x_bar[0], C.u_bar[0] = x, u
        C.rho = np.zeros((21, 4))
        C.rho[1] = [0.2, -0.1, 0.3, -0.4]
        C.P = np.diag([1., 2., 3., 4.])
        F_bar = C.F(x, u)

        def bellman(z):
            x, u = z[:4], z[4:]
            dx = C.F(x, u) - F_bar
            return C.dt/2 * (x @ C.Q @ x + u @ C.R @ u) \
                + C.rho[1] @ dx + 0.5 * dx @ C.P @ dx

        H = jax.hessian(bellman)(jnp.concatenate((x, u)))
        H_xx, H_xu, H_uu = C.local_hessians(0, C.Fx(x, u), C.Fu(x, u))
        np.testing.assert_allclose(H_xx, H[:4, :4], rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(H_xu, H[4:, :4], rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(H_uu, H[4:, 4:], rtol=1e-10, atol=1e-12)

    def test_ddp_optimization(self):
        C = DDP(**self.params)
        result = C.optimize(self.x0, self.xg)
        self.assertEqual(result.status, 'CONVERGED')
        self.assertTrue(np.isfinite(result.J))
        self.assertLess(result.J, result.Ji[0])
        self.assertTrue(np.all(np.diff(result.Ji) <= 0))
        self.assertAlmostEqual(result.J, C.J(self.xg, result.x, result.u))
        self.assertIs(C.history[-1], result)

    def test_controller_examples(self):
        output = StringIO()
        with redirect_stdout(output):
            runs = x_example_controllers(self.model)
        self.assertEqual(set(runs), {'LQR', 'iLQR', 'DDP'})
        for name, run in runs.items():
            with self.subTest(controller=name):
                x, u, dt = run
                self.assertIn(f'{name} SUCCESS:', output.getvalue())
                self.assertEqual(x.shape, (101, 4))
                self.assertEqual(u.shape, (100, 1))
                self.assertEqual(dt, 0.02)
                self.assertTrue(np.isfinite(x).all() and np.isfinite(u).all())
                self.assertIn('srcdoc=', animate(self.model, x, dt, torque=u)._repr_html_())
                eN = x[-1] - self.xg
                self.assertLess(np.max(np.abs(eN[:2])), np.deg2rad(0.2))
                self.assertLess(np.max(np.abs(eN[2:])), 0.01)

    def test_controller_failure_isolation(self):
        failed = TrajectoryResult(np.empty((0, 4)), np.empty((0, 1)),
                                  np.inf, 'FAILED', 1, [], error='Nonfinite state')
        valid = TrajectoryResult(np.zeros((101, 4)), np.zeros((100, 1)),
                                 1., 'CONVERGED', 1, [1.])
        output = StringIO()
        with redirect_stdout(output), patch.object(LQR, 'optimize', return_value=failed), \
                patch.object(iLQR, 'optimize', return_value=valid) as optimize:
            runs = x_example_controllers(self.model)
        self.assertEqual(set(runs), {'iLQR', 'DDP'})
        self.assertEqual(optimize.call_count, 2)
        self.assertTrue(all(len(call.args) == 2 for call in optimize.call_args_list))
        self.assertIn('LQR seed unavailable', output.getvalue())
        self.assertTrue(all(np.isfinite(x).all() and np.isfinite(u).all() for x, u, dt in runs.values()))

    def test_finite_stopped_run_retained(self):
        C = iLQR(**self.params)
        C.rollout(self.x0)
        for status in ('FAILED', 'ITERATION_LIMIT'):
            with self.subTest(status=status):
                result = TrajectoryResult(C.x_bar.copy(), C.u_bar.copy(),
                                          C.J(self.xg, C.x_bar, C.u_bar), status, 1, [])
                output = StringIO()
                with redirect_stdout(output), patch.object(C, 'optimize', return_value=result):
                    run = run_controller(C, self.x0, self.xg)
                self.assertIsNotNone(run)
                np.testing.assert_array_equal(run[0], result.x)
                self.assertIn(status, output.getvalue())
                self.assertIn('finite run retained', output.getvalue())
                self.assertNotIn('SUCCESS', output.getvalue())
