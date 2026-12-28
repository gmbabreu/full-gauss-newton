"""Check ordinary GN against an explicit logit Jacobian/Hessian on CPU."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from EasyLM.gn_diagnostics import gn_quadratic_summary, measure_gn_quadratic
from EasyLM.jax_utils import CustomTrainState, JaxRNG, global_norm
from EasyLM.jax_utils import (
    cross_entropy_loss_and_accuracy, cross_entropy_loss_and_accuracy_with_weight_decay,
)

TREE = ast.parse((Path(__file__).resolve().parents[1] /
                  'EasyLM/models/llama/llama_train_gn.py').read_text())


def load(name, ns):
    node = next(n for n in ast.walk(TREE)
                if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<trainer>', 'exec'), ns)
    return ns[name]


@pytest.mark.parametrize('micro', [1, 3])
@pytest.mark.parametrize('mu', [0., .01])
def test_penalty_free_gradient_and_loss(micro, mu):
    class State(CustomTrainState):
        last_grad: object = None

        def apply_gradients(self, *, grads, **kwargs):
            return super().apply_gradients(grads=grads, last_grad=grads, **kwargs)

    p0 = jnp.linspace(-.3, .4, 12).reshape(3, 4)
    p = p0 + .1
    features = jnp.arange(30, dtype=jnp.float32).reshape(5, 2, 3) / 20.
    targets = jnp.arange(10).reshape(5, 2) % 4
    masks = jnp.array([[1, 1], [1, 0], [0, 0], [1, 1], [0, 1]])
    batch = dict(input_tokens=features, target_tokens=targets, loss_masks=masks)

    def logits(param, inputs):
        return jnp.sin(inputs @ param)

    def loss(z):
        return cross_entropy_loss_and_accuracy(z.reshape(5, 2, 4), targets, masks)[0]

    ns = dict(jax=jax, jnp=jnp, linearize=jax.linearize, linear_transpose=jax.linear_transpose,
              FLAGS=NS(n_micro=micro, gn_damping_mu=mu), data_shards=1, JaxRNG=JaxRNG,
              global_norm=global_norm, with_sharding_constraint=lambda x, _: x,
              PS=lambda *a: None, get_gpu_memory=lambda: [0], lr_sched=lambda _: .01,
              LLaMAConfigurator=NS(rng_keys=lambda: ['dropout']),
              model=NS(apply=lambda p, x, **_: NS(logits=logits(p['w'], x))),
              cross_entropy_loss_and_accuracy=cross_entropy_loss_and_accuracy,
              cross_entropy_loss_and_accuracy_with_weight_decay=cross_entropy_loss_and_accuracy_with_weight_decay)
    for name in ('microbatch_groups', 'weighted_microbatch_sum', 'iterative_gn_microbatch'):
        load(name, ns)
    solve = jax.jit(load('train_step_gauss_newton', ns))
    ns.update(gn_quadratic_summary=gn_quadratic_summary, measure_gn_quadratic=measure_gn_quadratic)
    measure = jax.jit(load('gn_quadratic_metrics', ns))
    tx = optax.adamw(.01, weight_decay=.001)
    actual = State.create(apply_fn=None, params={'w': p}, tx=tx)
    expected = p
    expected_slots = tx.init({'w': p})
    z = logits(p0, features).reshape(-1)
    J = jax.jacfwd(lambda q: logits(q.reshape(3, 4), features).reshape(-1))(p0.reshape(-1))
    g = J.T @ jax.grad(loss)(z)
    G = J.T @ jax.hessian(loss)(z) @ J
    key = jax.random.PRNGKey(17)
    maxima = {'gradient': 0., 'quadratic': 0., 'parameters': 0., 'removed_penalty': 0., 'final_loss': 0.}
    cached = {'w': p0}
    for i in range(10):
        d = (actual.params['w'] - p0).reshape(-1)
        gradient = (g + G @ d + mu * d).reshape(3, 4)
        expected_loss = loss(z) + g @ d + .5 * d @ G @ d
        legacy_loss = cross_entropy_loss_and_accuracy_with_weight_decay(
            logits(p0, features), targets, actual.params, {'w': p0}, masks, weight_decay=.01)[0]
        penalty = .01 * jnp.mean(d**2)
        maxima['removed_penalty'] = max(maxima['removed_penalty'], float(jnp.abs(legacy_loss - loss(z) - penalty)))
        np.testing.assert_allclose(legacy_loss - loss(z), penalty, atol=1e-7)
        solve_key = key
        # Match the original post-update diagnostic at the next pre-update iterate.
        fast, fast_key, fast_metrics, cached, improvement = solve(
            actual, {'w': p0}, key, batch, jnp.bool_(i == 0), cached)
        if i:
            np.testing.assert_array_equal(improvement, previous_improvement)
        actual, key, metrics = solve(actual, {'w': p0}, key, batch, jnp.bool_(True))
        for x, y in zip(jax.tree.leaves((actual, key, metrics)), jax.tree.leaves((fast, fast_key, fast_metrics))):
            np.testing.assert_array_equal(x, y)
        maxima['gradient'] = max(maxima['gradient'], float(jnp.max(jnp.abs(actual.last_grad['w'] - gradient))))
        maxima['quadratic'] = max(maxima['quadratic'], float(jnp.abs(metrics['linear_model_loss'] - expected_loss)))
        np.testing.assert_allclose(actual.last_grad['w'], gradient, atol=1e-6)
        np.testing.assert_allclose(metrics['linear_model_loss'], expected_loss, atol=1e-6)
        # Even for K=1 the final diagnostic must use the updated displacement.
        final_d = (actual.params['w'] - p0).reshape(-1)
        final_loss = loss(z) + g @ final_d + .5 * final_d @ G @ final_d
        diagnostic = measure({'w': p0}, actual.params, solve_key, batch)
        previous_improvement = diagnostic['gn_quad/loss_improvement']
        logged = diagnostic['gn_quad/inner_loss']
        maxima['final_loss'] = max(maxima['final_loss'], float(jnp.abs(logged - final_loss)))
        np.testing.assert_allclose(logged, final_loss, atol=1e-6)
        d_expected = (expected - p0).reshape(-1)
        updates, expected_slots = tx.update(
            {'w': (g + G @ d_expected + mu * d_expected).reshape(3, 4)},
            expected_slots, {'w': expected})
        expected = optax.apply_updates({'w': expected}, updates)['w']
        maxima['parameters'] = max(maxima['parameters'], float(jnp.max(jnp.abs(actual.params['w'] - expected))))
        np.testing.assert_allclose(actual.params['w'], expected, atol=1e-6)
    print(f'n_micro={micro}, damping={mu}: {maxima}')
