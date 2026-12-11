"""CPU tests of the trainer's cyclic host routing and frozen GN quadratic."""
import ast
import contextlib
import io
import numbers
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from EasyLM.training_progress import TrainingProgress

SOURCE = Path(__file__).resolve().parents[1] / 'EasyLM/models/llama/llama_train_gn.py'
TREE = ast.parse(SOURCE.read_text())


def function(name):
    return next(n for n in ast.walk(TREE) if isinstance(n, ast.FunctionDef) and n.name == name)


def execute(nodes, ns):
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
                 str(SOURCE), 'exec'), ns)


def helpers():
    ns = dict(numbers=numbers, jax=jax, jnp=jnp, linearize=jax.linearize,
              linear_transpose=jax.linear_transpose)
    execute([function(name) for name in (
        'validate_inner_batch_splits', 'inner_split_size', 'split_inner_solve_batch',
        'microbatch_groups', 'weighted_microbatch_sum', 'iterative_gn_microbatch',
        'gn_quadratic_summary', 'measure_gn_quadratic')], ns)
    return ns


def flags(**changes):
    values = dict(inner_batch_splits=4, gauss_newton=True, optimizer_type='adamw',
                  single_batch_inner=True, adaptive_inner_loop=False, inner_loop_iter=9,
                  train_batch_growth_interval=0, n_micro=1, log_gn_quadratic=True,
                  log_freq=1, log_inner_steps=False, inner_loop_wd=0.,
                  weight_average=False, linesearch=True, export_update_geometry=True)
    values.update(changes)
    return NS(**values)


def batch():
    return dict(input_tokens=np.arange(24, dtype=np.float32).reshape(8, 3) / 10,
                target_tokens=np.arange(8, dtype=np.float32)[:, None] / 5,
                loss_masks=np.ones((8, 1), dtype=np.float32))


def logits(p, b):
    return jnp.sin(b['input_tokens'] @ p)[:, None]


def loss(z, b):
    return .5 * jnp.mean(b['loss_masks'] * (z - b['target_tokens']) ** 2)


def explicit_operator(base, b):
    z = np.asarray(logits(base, b)).reshape(-1)
    x = b['input_tokens']
    J = np.cos(x @ np.asarray(base))[:, None] * x
    w = b['loss_masks'].reshape(-1) / len(x)
    return J.T @ (w * (z - b['target_tokens'].reshape(-1))), J.T @ (w[:, None] * J)


def adam(p, m, v, g, t, xp):
    m = .9 * m + .1 * g
    v = .999 * v + .001 * g * g
    p = p - .003 * (m / (1 - .9 ** t)) / (xp.sqrt(v / (1 - .999 ** t)) + 1e-8)
    return p, m, v


class SplitTest(unittest.TestCase):
    def test_guard_and_shapes(self):
        ns = helpers()
        check = ns['validate_inner_batch_splits']
        check(flags())
        check(flags(inner_batch_splits=1, gauss_newton=False, single_batch_inner=False))
        for changes in (dict(inner_batch_splits=0), dict(inner_batch_splits=True),
                        dict(gauss_newton=False), dict(optimizer_type='cg'),
                        dict(single_batch_inner=False), dict(adaptive_inner_loop=True),
                        dict(inner_loop_iter=3)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                check(flags(**changes))
        data = batch()
        split = ns['split_inner_solve_batch']
        self.assertIs(split(data, 1, 1, 1)[0], data)
        for n, shards, micro in ((3, 1, 1), (4, 4, 1), (4, 1, 0), (16, 1, 1)):
            with self.subTest(n=n, shards=shards, micro=micro), self.assertRaises(ValueError):
                split(data, n, shards, micro)
        with self.assertRaises(ValueError):
            split(dict(data, loss_masks=data['loss_masks'][:-1]), 4, 1, 1)
        pieces = split(data, 4, 2, 1)
        for key in data:
            np.testing.assert_array_equal(np.concatenate([p[key] for p in pieces]), data[key])
            self.assertTrue(all(np.shares_memory(p[key], data[key]) for p in pieces))

    def route(self, splits, single=True):
        ns = helpers()
        data = batch()
        metadata = {'dataset_total_tokens': data['input_tokens'].size}
        progress = TrainingProgress()
        base = jnp.array([.2, -.1, .3], dtype=jnp.float32)
        seen, measured, geometry = [], [], []
        config = flags(inner_batch_splits=splits, single_batch_inner=single)
        def train(state, params0, rng, b, wd, last):
            p, m, v, t = state
            self.assertIs(params0, base)
            seen.append(b)
            _, groups = ns['microbatch_groups'](len(b['input_tokens']), 1, 1)
            _, g, _ = ns['iterative_gn_microbatch'](b, groups, params0, p, logits, loss, last)
            p, m, v = adam(p, m, v, g, t + 1, jnp)
            return (p, m, v, t + 1), rng + 1, {}
        # Supply an object with params for the real host diagnostic statements.
        def step(state, params0, rng, b, wd, last):
            result, rng, metrics = train(state.values, params0, rng, b, wd, last)
            return NS(params=result[0], values=result), rng, metrics
        def quadratic(p0, p, rng, b):
            measured.append(b)
            return ns['measure_gn_quadratic'](lambda q: logits(q, b), lambda z: loss(z, b), p0, p)
        # Execute the actual loader charging closure, not a second implementation.
        wrapper = ast.parse('def make(dataset, FLAGS, progress):\n    actual_solve_batch_size = None\n    replay_ls = None\n    return pull_training_batch\n').body[0]
        wrapper.body.insert(-1, function('pull_training_batch'))
        execute([wrapper], ns)
        pull = ns['make'](iter([(data, metadata)] * 10), config, progress)
        fetch = next(n for n in ast.walk(TREE) if isinstance(n, ast.If)
                     and ast.unparse(n.test) == 'FLAGS.single_batch_inner'
                     and any(isinstance(c, ast.Assign) and ast.unparse(c.targets[0]) ==
                             '(single_batch_, single_dataset_metrics_)' for c in n.body))
        # Extract precisely the actual nonadaptive solve, up to line search.
        block = next(n.orelse for n in ast.walk(TREE) if isinstance(n, ast.If)
                     and any(isinstance(c, ast.Assign) and ast.unparse(c.targets[0]) ==
                             'outer_params_before' for c in n.orelse))
        end = next(i for i, n in enumerate(block) if isinstance(n, ast.If)
                   and ast.unparse(n.test) == 'FLAGS.linesearch')
        # Sharding is replaced by identity on CPU; GN computations use real JAX.
        host = dict(ns, FLAGS=config, pull_training_batch=pull, step=0,
                    train_state=NS(params=base), inner_state=NS(params=base,
                        values=(base, jnp.zeros_like(base), jnp.zeros_like(base), 0)),
                    sharded_rng=0, data_shards=1, do_condition=True, geometry_exported=False,
                    sharded_train_step=step, sharded_gn_quadratic_metrics=quadratic,
                    capture_update_geometry=lambda p0, p, b: geometry.append(b),
                    PS=lambda *args: None,
                    jax=NS(tree=jax.tree, lax=NS(with_sharding_constraint=lambda x, spec: x)))
        with contextlib.redirect_stdout(io.StringIO()):
            execute([fetch] + block[:end], host)
        self.assertEqual(progress.phase_solve_tokens, data['input_tokens'].size * (1 if single else 9))
        self.assertEqual(progress.phase_linesearch_tokens, 0)
        expected = [np.arange(8)] * 9 if splits == 1 else [np.arange(2) + 2 * (i % 4) for i in range(9)]
        p = np.asarray(base).copy(); m = np.zeros_like(p); v = np.zeros_like(p)
        for t, (b, indices) in enumerate(zip(seen, expected), 1):
            for key in data:
                np.testing.assert_array_equal(b[key], data[key][indices])
            g, G = explicit_operator(base, {k: val[indices] for k, val in data.items()})
            p, m, v = adam(p, m, v, g + G @ (p - np.asarray(base)), t, np)
        self.assertEqual(len(seen), 9)
        actual = host['inner_state'].values
        np.testing.assert_allclose(actual[0], p, atol=1e-6)
        np.testing.assert_allclose(actual[1], m, atol=1e-6)
        np.testing.assert_allclose(actual[2], v, atol=1e-6)
        for b in (measured[0], geometry[0], host['condition_batch']):
            for key in data:
                np.testing.assert_array_equal(b[key], data[key])
        g, G = explicit_operator(base, data)
        d = p - np.asarray(base)
        pred = -g @ d - .5 * d @ G @ d
        logged = float(host['metrics']['gn_quad/loss_improvement'])
        self.assertAlmostEqual(logged, float(pred), places=6)
        print(f'splits={splits}, single={single}: parameter max error '
              f'{np.max(np.abs(np.asarray(actual[0])-p)):.3e}, '
              f'full quadratic error {abs(logged-pred):.3e}')

    def test_cyclic_partial_cycle_and_full_diagnostics(self):
        self.route(4)

    def test_legacy_single_batch(self):
        self.route(1)

    def test_legacy_fresh_batch(self):
        self.route(1, single=False)


if __name__ == '__main__':
    unittest.main()
