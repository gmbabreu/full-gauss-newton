"""CPU checks for the plain first-order SGD baseline."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from EasyLM.optimizers import OptimizerFactory


class FirstOrderSGDTest(unittest.TestCase):
    def test_clipped_sgd_with_decay(self):
        cfg = OptimizerFactory.get_default_config()
        cfg.type = 'sgd'
        cfg.adamw_optimizer.update(dict(
            lr_sched='cosine', lr=0.1, init_lr=0.01, end_lr=0.01,
            lr_warmup_steps=1, lr_decay_steps=3, weight_decay=0.02,
            clip_gradient=1.0))
        tx, info = OptimizerFactory.get_optimizer(cfg)
        p = jnp.array([0.2, -0.3])
        state = tx.init(p)
        x = np.array([[1., 2.], [3., -2.]])
        for k, lr in enumerate([0.01, 0.1, 0.055, 0.01]):
            y = np.array([1., -2.]) if k == 0 else x @ np.asarray(p) + 0.01
            g = jax.grad(lambda w: 0.5 * jnp.sum((jnp.asarray(x) @ w - y)**2))(p)
            u, state = tx.update(g, state, p)
            exact = x.T @ (x @ np.asarray(p) - y)
            expected = -lr * (exact / max(1., np.linalg.norm(exact)) + 0.02 * np.asarray(p))
            self.assertAlmostEqual(float(info['learning_rate_schedule'](k)), lr)
            np.testing.assert_allclose(u, expected, atol=2e-7)
            p = p + u


if __name__ == '__main__':
    unittest.main()
