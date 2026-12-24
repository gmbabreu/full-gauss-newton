"""CPU checks for GN inner optimizer setup without importing the trainer."""
import unittest

import jax.numpy as jnp
import numpy as np
import optax

from EasyLM.gn_optimizers import build_optimizer, create_param_selector, get_global_lr_sched


class GNOptimizerTest(unittest.TestCase):
    def test_schedule_boundaries(self):
        # Four solves of four steps each. The global+inner cosine schedule
        # historically joins at step zero, so the first solve uses the second peak.
        high = (1 + np.cos(np.pi / 4)) / 2
        low = 1 - high
        for name, expected in {
            'global_cosine': [1., high, .5, low, 0.],
            'constant': [1.] * 5,
            'constant_with_inner_cosine': [1., 1., 1., 1., 0.],
            'cosine_with_global_schedule': [high, .5, low, 0., 0.],
        }.items():
            with self.subTest(name=name):
                schedule = get_global_lr_sched(name, 1., 4, 4, 0., 0., 0.)
                np.testing.assert_allclose([schedule(i) for i in range(0, 17, 4)],
                                           expected, atol=1e-7)
                if name.endswith('inner_cosine') or name == 'cosine_with_global_schedule':
                    np.testing.assert_allclose(schedule(2), expected[0] / 2, atol=1e-7)

    def test_classical_sgd_momentum(self):
        tx = build_optimizer(.25, .9, .95, optimizer_type='sgd', inner_sgd_momentum=.5)
        state = tx.init(jnp.zeros(()))
        for grad, expected in [(2., -.5), (-1., 0.), (1., -.25)]:
            update, state = tx.update(jnp.array(grad), state)
            self.assertEqual(float(update), expected)

    def test_adamw_clips_before_accumulating_moments(self):
        for b1 in (0., .9):
            with self.subTest(b1=b1):
                tx = build_optimizer(.01, b1, .95, grad_clip=1., wd=.001)
                ref = optax.adamw(.01, b1=b1, b2=.95, weight_decay=.001, mu_dtype=jnp.float32)
                p = jnp.array([1., -2.])
                state, ref_state = tx.init(p), ref.init(p)
                for grad, clipped in [([3., 4.], [.6, .8]), ([0., -.5], [0., -.5])]:
                    update, state = tx.update(jnp.array(grad), state, p)
                    expected, ref_state = ref.update(jnp.array(clipped), ref_state, p)
                    np.testing.assert_array_equal(update, expected)

    def test_muon_routing(self):
        params = {'params': {'transformer': {'wte': {'embedding': 0},
                                             'h': {'kernel': 0, 'scale': 0}},
                             'lm_head': {'kernel': 0}}}
        self.assertEqual(create_param_selector(params), {
            'params': {'transformer': {'wte': {'embedding': 'adamw'},
                                       'h': {'kernel': 'muon', 'scale': 'muon'}},
                       'lm_head': {'kernel': 'adamw'}}})
