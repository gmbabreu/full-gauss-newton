"""Exercise the trainer's SGD factory on CPU without initializing the LLaMA stack."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

import jax
import jax.numpy as jnp
import numpy as np
import optax


TRAINER = Path(__file__).resolve().parents[1] / 'EasyLM/models/llama/llama_train_gn.py'


class InnerSGDTest(unittest.TestCase):
    def test_half_rate_retry_on_unstable_quadratic(self):
        tree = ast.parse(TRAINER.read_text())
        step = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                    and n.name == 'train_step_gauss_newton')
        retry = next(n for n in step.body if isinstance(n, ast.If)
                     and ast.unparse(n.test) == 'retry')
        update = compile(ast.Module(body=retry.body, type_ignores=[]), str(TRAINER), 'exec')
        matrix = np.diag([4., 1.])
        target = np.ones(2)
        tx = optax.sgd(0.09, 0.99, nesterov=True)
        x = jnp.zeros(2)
        slots = tx.init(x)
        expected = np.zeros(2)
        velocity = np.zeros(2)
        for i in range(32):
            grad = matrix.T @ (matrix @ expected - target)
            velocity = 0.99 * velocity + grad
            expected -= 0.045 * (grad + 0.99 * velocity)
            state = SimpleNamespace(step=i, tx=tx, opt_state=slots, params=x, replace=SimpleNamespace)
            ns = dict(train_state=state, grads=matrix.T @ (matrix @ x - target), jax=jax, optax=optax)
            exec(update, ns)
            x, slots = ns['train_state'].params, ns['train_state'].opt_state
            np.testing.assert_allclose(x, expected, rtol=2e-6, atol=3e-7)
        self.assertGreater(1 - 0.5 * np.sum((matrix @ x - target)**2), 0.95)

    def test_dense_quadratic(self):
        tree = ast.parse(TRAINER.read_text())
        factory = next(node for node in ast.walk(tree)
                       if isinstance(node, ast.FunctionDef) and node.name == 'build_optimizer')
        default = next(ast.literal_eval(kw.value) for node in ast.walk(tree)
                       if isinstance(node, ast.Call) for kw in node.keywords
                       if kw.arg == 'inner_sgd_nesterov')
        self.assertIs(default, False)
        flags = SimpleNamespace(inner_sgd_momentum=0.9, inner_sgd_nesterov=default)
        namespace = dict(FLAGS=flags, optax=optax)
        exec(compile(ast.Module(body=[factory], type_ignores=[]), str(TRAINER), 'exec'),
             namespace)

        matrix = np.array([[1., 2.], [3., -0.2], [0.2, 0.1]])
        target = np.array([0.4, -0.3, 0.1])
        eta, mu = 0.03, flags.inner_sgd_momentum

        def loss(x):
            return 0.5 * jnp.sum((jnp.asarray(matrix) @ x - target) ** 2)

        for nesterov in (False, True):
            with self.subTest(nesterov=nesterov):
                if nesterov:
                    flags.inner_sgd_nesterov = True
                optimizer = namespace['build_optimizer'](eta, 0., 0., optimizer_type='sgd')
                x = jnp.zeros(2)
                state = optimizer.init(x)
                expected = np.zeros(2)
                velocity = np.zeros(2)
                for _ in range(32):
                    gradient = matrix.T @ (matrix @ expected - target)
                    velocity = mu * velocity + gradient
                    expected -= eta * (gradient + mu * velocity if nesterov else velocity)
                    updates, state = optimizer.update(jax.grad(loss)(x), state, x)
                    x = optax.apply_updates(x, updates)
                    np.testing.assert_allclose(x, expected, atol=1e-7, rtol=1e-6)
