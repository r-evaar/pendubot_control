from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from src import controllers_base, correction
from src.controllers import ControllerParams
from src.evaluation import default_scenarios, display_run, load, optimize, replay, save
from src.model import PendubotModel
from src.policy import Policy


class TestEvaluation(unittest.TestCase):
    def setUp(self):
        self.model = PendubotModel()
        self.params = ControllerParams(np.eye(4), 10*np.eye(4), np.array([[.1]]), N=20)
        self.xg = np.array([np.pi,0.,0.,0.])

    def test_policy_kick_and_handoff(self):
        policy = Policy(self.model, self.params, self.xg, hold=.2)
        plan = dict(x=np.broadcast_to(self.xg, (21,4)), u=np.zeros((20,1)),
                    gains=np.broadcast_to(policy.K, (20,1,4)))
        data = policy.execute(self.xg, plan, 'closed_loop', substeps=4,
                              kick=[.05,-.05], kick_time=.2)
        self.assertEqual(data['fine_x'].shape, (121,4))
        self.assertEqual(data['kick_step'], 10)
        self.assertIsNone(data['failure_time'])
        np.testing.assert_allclose(data['kick_after']-data['kick_before'], [0,0,.05,-.05])
        np.testing.assert_allclose(data['u'][20], -policy.K@(data['x'][20]-self.xg))
        self.assertLess(policy.spectral_radius, 1.)

    def test_study_save_load_replay(self):
        self.assertEqual(len(default_scenarios(6.)), 21)
        results = optimize(self.model, self.params, {'zero': np.zeros((20,1))},
                           x0=self.xg, modes=('iLQR','LQR'), scenarios={'nominal': {}},
                           substeps=(1,), hold=.2, checks=False)
        self.assertEqual({r['mode'] for r in results['runs']},
                         {'open_loop','open_then_lqr','closed_loop','lqr_only'})
        for row in results['runs']:
            self.assertTrue(row['metrics']['capture'])
            self.assertEqual(len(row['x']), len(row['u'])+1)
        with TemporaryDirectory() as directory:
            loaded = load(save(results, Path(directory)/'study.json'))
        second = replay(loaded)
        for a, b in zip(loaded['runs'], second['runs']):
            np.testing.assert_array_equal(a['x'], b['x'])
            np.testing.assert_array_equal(a['u'], b['u'])
        self.assertIn('Pendubot animation', display_run(loaded)._repr_html_())

    def test_base_study_isolates_failed_planner(self):
        params = replace(self.params, use_corrections=False)
        with patch.object(correction, 'invalid_run', side_effect=AssertionError('Used a correction')), \
             patch.object(controllers_base.DDP, 'backward_pass', side_effect=np.linalg.LinAlgError('Singular matrix')) as backward:
            results = optimize(self.model, params, {'zero': np.zeros((20,1))}, x0=self.xg,
                               modes=('iLQR','DDP'), scenarios={'nominal': {}}, substeps=(1,),
                               hold=.2, checks=False)
        self.assertEqual(backward.call_count, 2) # Warm-up and solve.
        planned, failed = results['plans']
        self.assertEqual(planned['gain_damping'], 0.)
        self.assertEqual(failed['status'], 'FAILED')
        self.assertEqual((failed['iterations'], failed['backward_failures']), (1, 1))
        self.assertIsNone(failed['gains'])
        self.assertIn('Singular matrix', failed['error'])
        with TemporaryDirectory() as directory:
            loaded = load(save(results, Path(directory)/'study.json'))
        self.assertFalse(loaded['params']['use_corrections'])
        self.assertEqual([r['error'] for r in replay(loaded)['runs']], [r['error'] for r in loaded['runs']])
