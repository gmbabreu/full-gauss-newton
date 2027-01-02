"""Exercise the actual GN trainer step on CPU with a tiny nonlinear model."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import unittest

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as PS
from jax.experimental.pjit import pjit
import numpy as np
import optax
from flax.training.train_state import TrainState

TRAINER = Path(__file__).resolve().parents[1] / 'EasyLM/models/llama/llama_train_gn.py'
TREE = ast.parse(TRAINER.read_text())


def extract(*names):
    nodes = [next(n for n in ast.walk(TREE)
                  if isinstance(n, ast.FunctionDef) and n.name == name)
             for name in names]
    return compile(ast.Module(body=nodes, type_ignores=[]), str(TRAINER), 'exec')


def logits(w, x):
    u = x @ w['a'] + w['b']
    return jnp.sin(u) + .2 * u**2


def loss(z, tokens, *args, **kwargs):
    return -jnp.mean(jax.nn.log_softmax(z)[jnp.arange(len(z)), tokens]), 0


def dot(a, b):
    return sum(jnp.sum(x * y) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))


class RNG:
    def __init__(self, key):
        self.key = key

    def __call__(self, *args):
        self.key, out = jax.random.split(self.key)
        return out


def get_env(beta, n_micro):
    flags = SimpleNamespace(gn_grad_ema_beta=beta, n_micro=n_micro,
                            gn_damping_mu=0., gauss_newton=True,
                            optimizer_type='adamw', single_batch_inner=True,
                            linesearch=False, adaptive_inner_loop=False)
    env = dict(jax=jax, jnp=jnp, math=math, FLAGS=flags, PS=PS, data_shards=1,
               linearize=jax.linearize, linear_transpose=jax.linear_transpose,
               global_norm=optax.global_norm, tree_dot=dot,
               model=SimpleNamespace(apply=lambda w, x, **kw: SimpleNamespace(logits=logits(w, x))),
               LLaMAConfigurator=SimpleNamespace(rng_keys=lambda: ()),
               JaxRNG=RNG, with_sharding_constraint=lambda x, _: x,
               cross_entropy_loss_and_accuracy_with_weight_decay=loss,
               lr_sched=lambda _: .01, get_gpu_memory=lambda: (0,))
    exec(extract('microbatch_groups', 'weighted_microbatch_sum',
                 'iterative_gn_microbatch', 'validate_gn_grad_ema',
                 'update_gn_grad_ema', 'train_step_gauss_newton'), env)
    return env


def explicit(w, batch):
    x = np.asarray(batch['input_tokens'], dtype=np.float64)
    u = x @ np.asarray(w['a'], dtype=np.float64) + np.asarray(w['b'])
    z = np.sin(u) + .2 * u**2
    p = np.exp(z - z.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    design = np.concatenate((x, np.ones((len(x), 1))), axis=1)
    J = np.einsum('ij,ik,kl->ikjl', design, np.cos(u) + .4*u, np.eye(3))
    J = J.reshape(len(x), 3, -1)
    y = np.eye(3)[np.asarray(batch['target_tokens'])]
    g = np.einsum('ij,ijk->k', p-y, J) / len(x)
    G = sum(a.T @ (np.diag(q)-np.outer(q, q)) @ a for a, q in zip(J, p)) / len(x)
    return -np.mean(np.sum(y*np.log(p), axis=1)), g, G


def flat(tree):
    return np.concatenate([np.asarray(x).ravel() for x in jax.tree.leaves(tree)])


def unflat(x, like):
    return dict(a=jnp.array(x[:like['a'].size].reshape(like['a'].shape), jnp.float32),
                b=jnp.array(x[like['a'].size:], jnp.float32))


class GNGradientEMATest(unittest.TestCase):
    def test_validation(self):
        env = get_env(0., 1)
        check = env['validate_gn_grad_ema']
        config = env['FLAGS']
        for beta in (-.1, 1., float('nan'), float('inf')):
            config.gn_grad_ema_beta = beta
            with self.assertRaises(ValueError):
                check(config)
        config.gn_grad_ema_beta = .5
        check(config)
        for key, value in [('gauss_newton', False), ('optimizer_type', 'cg'),
                           ('single_batch_inner', False), ('adaptive_inner_loop', True),
                           ('linesearch', True)]:
            original = getattr(config, key)
            setattr(config, key, value)
            with self.assertRaises(ValueError):
                check(config)
            config.gn_grad_ema_beta = 0.
            check(config)
            config.gn_grad_ema_beta = .5
            setattr(config, key, original)

    def test_host_updates_moment_only_on_first_inner_step(self):
        route = next(n for n in ast.walk(TREE) if isinstance(n, ast.If)
                     and ast.unparse(n.test) == 'FLAGS.gn_grad_ema_beta > 0.0'
                     and any(isinstance(c, ast.Assign)
                             and ast.unparse(c.targets[0]) == '(inner_state, sharded_rng, metrics, grad_ema)'
                             for c in n.body))
        code = compile(ast.Module(body=[route], type_ignores=[]), str(TRAINER), 'exec')
        for beta in (0., .5):
            env = get_env(beta, 1)
            env['FLAGS'].inner_loop_wd = 0.
            fn = Mock(return_value=('candidate', 'rng', {}, 'updated') if beta else ('candidate', 'rng', {}))
            env.update(sharded_train_step=fn, inner_state='candidate',
                       train_state=SimpleNamespace(params='base'), sharded_rng='rng',
                       batch='batch', is_last_step=False, step=12, start_step=10)
            if beta:
                env['grad_ema'] = 'initial'
            for i in range(3):
                env['i'] = i
                exec(code, env)
                args = fn.call_args.args
                self.assertEqual(len(args), 8 if beta else 6)
                if beta:
                    self.assertEqual(int(args[-1]), 3 if i == 0 else 0)
                    self.assertEqual(args[-2], 'initial' if i == 0 else 'updated')
                else:
                    self.assertNotIn('grad_ema', env)

    def test_inner_steps_against_dense_quadratic(self):
        # Use the trainer's pjit definition, including its enabled state shardings.
        routing = next(n for n in ast.walk(TREE) if isinstance(n, ast.If)
                       and ast.unparse(n.test) == "FLAGS.gauss_newton and FLAGS.optimizer_type != 'cg'"
                       and any(isinstance(c, ast.Assign) and ast.unparse(c.targets[0]) == 'sharded_train_step'
                               for c in n.body))
        max_error = 0.
        for n_micro in (1, 3):
            for beta in (0., .5):
                for logging in (False, True):
                    with self.subTest(n_micro=n_micro, beta=beta, logging=logging):
                        env = get_env(beta, n_micro)
                        rng = np.random.default_rng(473)
                        w = dict(a=jnp.asarray(rng.normal(size=(4,3))*.28, jnp.float32),
                                 b=jnp.array([.1,-.3,.2], jnp.float32))
                        tx = optax.chain(optax.clip_by_global_norm(1.), optax.adamw(.01, weight_decay=.001))
                        state = TrainState.create(apply_fn=None, params=jax.tree.map(lambda x:x+.14,w), tx=tx)
                        ref = state
                        partition = jax.tree.map(lambda _:PS(), state)
                        env.update(pjit=pjit, train_state_partition=partition, batch_partition=PS())
                        with Mesh(np.array(jax.devices()[:1]).reshape(1,1), ('dp','fsdp')):
                            exec(compile(ast.Module(body=[routing], type_ignores=[]), str(TRAINER), 'exec'), env)
                            step = env['sharded_train_step']
                            zeros = jax.tree.map(jnp.zeros_like, w)
                            memory = (zeros, zeros, jnp.float32(0))
                            key = jax.random.PRNGKey(12)
                            history = []
                            for t in range(1,4):
                                batch = dict(input_tokens=jnp.array(rng.normal(size=(7,4))*(4 if t%2 else .4),jnp.float32),
                                             target_tokens=jnp.array(rng.integers(3,size=7)),
                                             loss_masks=jnp.ones(7))
                                q0,g,G = explicit(w,batch)
                                history.append(g/max(1.,np.linalg.norm(g)))
                                if t == 1:
                                    self.assertGreater(np.linalg.norm(g),1.)
                                expected = (np.average(history, axis=0, weights=beta**np.arange(t-1,-1,-1))
                                            if beta else g)
                                for i in range(3):
                                    d = flat(ref.params)-flat(w)
                                    r = expected+G@d
                                    val = q0+expected@d+.5*d@G@d
                                    args = (state,w,key,batch,0.,jnp.bool_(logging or i==2))
                                    out = step(*args,memory,jnp.int32(t if i==0 else 0)) if beta else step(*args)
                                    self.assertEqual(len(out),4 if beta else 3)
                                    state,key,metrics = out[:3]
                                    # Reference uses the same inner optimizer with independently evaluated dense residual.
                                    ref = ref.apply_gradients(grads=unflat(r,w))
                                    np.testing.assert_allclose(flat(state.params),flat(ref.params),atol=2e-6,rtol=2e-6)
                                    err = abs(float(metrics['linear_model_loss'])-val)
                                    max_error = max(max_error,err,abs(float(metrics['gradient_norm'])-np.linalg.norm(r)))
                                    np.testing.assert_allclose(metrics['linear_model_loss'],val,atol=3e-6)
                                    np.testing.assert_allclose(metrics['gradient_norm'],np.linalg.norm(r),atol=3e-6)
                                    if beta:
                                        previous = memory
                                        memory = out[3]
                                        np.testing.assert_allclose(flat(memory[0]), expected*(1-beta**t),atol=3e-6)
                                        np.testing.assert_allclose(flat(memory[1]), expected-g,atol=3e-6)
                                        np.testing.assert_allclose(metrics['b_norm'],np.linalg.norm(expected),atol=3e-6)
                                        if i:
                                            for a,b in zip(jax.tree.leaves(previous),jax.tree.leaves(memory)):
                                                np.testing.assert_array_equal(a,b)
                                    else:
                                        np.testing.assert_allclose(metrics['b_norm'],np.linalg.norm(g) if logging or i==2 else 0.,atol=3e-6)
                                w = jax.tree.map(lambda a,b:a+.25*(b-a), w, ref.params)
        print(f'Dense objective/residual norm max abs error: {max_error:.3g}')

if __name__ == '__main__':
    unittest.main()
