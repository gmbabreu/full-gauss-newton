"""Offline before/after trace of the production GN kernels and host update.

Run this same script with the checkout root as argument, in separate CPU
processes with identical dependencies. Only distributed sharding, model/data
I/O, and logging transport are replaced. The finite synthetic model includes
nonlinearity, a masked token, and a separate selection batch.
"""
import ast
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock
from functools import partial
from flax.traverse_util import flatten_dict, unflatten_dict

import jax
import jax.numpy as jnp
import numpy as np
import optax


def trace(root, *, p3=False, trials=False):
    sys.path.insert(0, str(root))
    from EasyLM.jax_utils import CustomTrainState
    from EasyLM.training_progress import TrainingProgress, configure_wandb_run
    sys.path.insert(0, str(root / 'scripts'))
    import run_experiment

    tree = ast.parse((root / 'EasyLM/models/llama/llama_train_gn.py').read_text())
    utils = ast.parse((root / 'EasyLM/jax_utils.py').read_text())

    def function(name, source=tree):
        return next(n for n in ast.walk(source)
                    if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name)

    # For AST-extracted host helpers, closures are represented by the test
    # namespace. Preserve every executable statement, including mutations.
    class HostScope(ast.NodeTransformer):
        def visit_Nonlocal(self, node):
            return ast.copy_location(ast.Global(names=node.names), node)

    def execute(nodes, ns, *, loop=False):
        if loop:
            nodes = [ast.For(target=ast.Name(id='_once', ctx=ast.Store()),
                             iter=ast.Tuple(elts=[ast.Constant(0)], ctx=ast.Load()),
                             body=nodes, orelse=[])]
        module = HostScope().visit(ast.Module(body=nodes, type_ignores=[]))
        exec(compile(ast.fix_missing_locations(module), str(root), 'exec'), ns)

    def assignment(name):
        return next(n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                    and ast.unparse(n.targets[0]) == name)

    main = function('main')
    branch = next(n for n in ast.walk(main) if isinstance(n, ast.If)
                  and ast.unparse(n.test) == "FLAGS.optimizer_type == 'cg'"
                  and any(isinstance(c, ast.Assign) and isinstance(c.targets[0], ast.Tuple)
                          and ast.unparse(c.targets[0].elts[0]) == 'candidate_params'
                          for c in n.body))
    ordinary = branch.orelse
    while len(ordinary) == 1 and isinstance(ordinary[0], ast.If):
        ordinary = ordinary[0].orelse
    growth = next(n for n in ast.walk(main) if isinstance(n, ast.If)
                  and ast.unparse(n.test) == 'k > 0')
    from cleanup_reporting import Reporting, cg_trace, definitions, payloads
    setup = definitions(tree)
    if p3:
        reporting = Reporting(main, execute)

    def serial(value):
        if isinstance(value, dict):
            return {key: serial(v) for key, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [serial(v) for v in value]
        if isinstance(value, (np.ndarray, jax.Array, np.generic)):
            return serial(np.asarray(value).tolist())
        if isinstance(value, float) and not np.isfinite(value):
            return str(value)
        return value

    class TracedState(CustomTrainState):
        last_grads: object = None

        def apply_gradients(self, *, grads, **kwargs):
            return super().apply_gradients(grads=grads, last_grads=grads, **kwargs)

    def state(st):
        return dict(params=st.params, opt_state=jax.tree.leaves(st.opt_state),
                    warmstart=st.warmstart_params, step=st.step,
                    grads=st.last_grads)

    # Exercise the unchanged prox-linear kernel, the live layerwise state
    # and weighted kernel, and the Muon selector against the same revision.
    from EasyLM.layerwise_utils import LayerState, get_layer_params, merge_layer_params
    legacy_ns = dict(jax=jax, jnp=jnp, optax=optax, lax=jax.lax,
        linearize=jax.linearize, linear_transpose=jax.linear_transpose,
        with_sharding_constraint=lambda x, _: x, PS=lambda *args: None,
        get_gpu_memory=lambda: [0], lr_sched=lambda _: .01,
        LLaMAConfigurator=NS(rng_keys=lambda: ['dropout']),
        flatten_dict=flatten_dict, unflatten_dict=unflatten_dict)
    for name in ('JaxRNG', 'cross_entropy_loss_and_accuracy_with_weight_decay', 'global_norm'):
        execute([function(name, utils)], legacy_ns)
    execute([function('build_optimizer'), function('train_step_jvp')], legacy_ns)
    matrix = jnp.linspace(-.3, .4, 12).reshape(3, 4)
    base = {'params': {'transformer': {'wte': {'embedding': matrix},
        'h': {'0': {'kernel': matrix}}}, 'lm_head': {'kernel': matrix}}}
    muon = legacy_ns['build_optimizer'](.01, .9, .95, 1., .001, 'muon')
    muon_params, slots = base, muon.init(base)
    for i in range(5):
        grads = jax.tree.map(lambda p: jnp.cos(p + i), muon_params)
        delta, slots = muon.update(grads, slots, muon_params)
        muon_params = optax.apply_updates(muon_params, delta)
    legacy = {'muon': serial(dict(params=muon_params, slots=jax.tree.leaves(slots)))}
    legacy_ns['model'] = NS(apply=lambda p, inputs, **kw: NS(logits=jnp.sin(
        inputs @ p['params']['transformer']['h']['0']['kernel'])))
    batch = dict(input_tokens=jnp.arange(30, dtype=jnp.float32).reshape(5, 2, 3) / 20,
                 target_tokens=jnp.arange(10).reshape(5, 2) % 4,
                 loss_masks=jnp.ones((5, 2)))
    p = jax.tree.map(lambda x: x + .1, base)
    layer_tree = ast.parse((root / 'EasyLM/models/llama/llama_train_gn_layerwise.py').read_text())
    execute([function('train_step_gauss_newton', layer_tree)], legacy_ns)
    legacy_ns.update(get_layer_params_partial=partial(get_layer_params, num_hidden_layers=2),
                     merge_layer_params_partial=partial(merge_layer_params, num_hidden_layers=2))
    for wd in (0., .01):
        tx = optax.adamw(.01)
        st = CustomTrainState.create(apply_fn=None, params=p, tx=tx)
        key = jax.random.PRNGKey(17)
        prox = jax.jit(legacy_ns['train_step_jvp'])
        layer_step = jax.jit(legacy_ns['train_step_gauss_newton'])
        layer = LayerState.create(full_params=p, tx=tx,
            apply_fn=None, layer=0, num_hidden_layers=2)
        # LayerState uses the same full-tree parameter shape for updates.
        layer_base = base
        prox_metrics, layer_metrics = [], []
        layer_key = key
        for _ in range(3):
            st, key, metrics = prox(st, base, key, batch, wd)
            layer, layer_key, lm = layer_step(layer, layer_base, layer_key, batch, wd)
            prox_metrics.append(metrics)
            layer_metrics.append(lm)
        legacy[str(wd)] = serial(dict(prox=dict(params=st.params, slots=jax.tree.leaves(st.opt_state),
            metrics=prox_metrics, rng=key), layer=dict(params=jax.tree.leaves(layer.layer_params),
            slots=jax.tree.leaves(layer.opt_state), metrics=layer_metrics, rng=layer_key)))

    results = {}
    # Keep the original penalty comparison matrix as the default mode.
    cases = [
        ('global_cosine', 1, 0., True, False, False, 'adamw', .9),
        ('global_cosine', 3, .03, True, True, True, 'adamw', .9),
        ('cosine_with_global_schedule', 3, 0., False, True, True, 'adamw', 0.),
        ('constant_with_inner_cosine', 1, .03, False, True, False, 'sgd', .9),
        ('constant', 3, 0., True, False, False, 'sgd', .9),
    ]
    cases = [(*case, 3, True, .8, 0.) for case in cases]
    if p3:
        # Schedule, microbatches, damping, search, EMA, growth, solver, b1,
        # K, inner logging, SGD momentum, fixed scale.
        cases = [
            ('global_cosine', 1, 0., True, False, False, 'adamw', .9, 60, False, 0., 0.),
            ('global_cosine', 3, .0001, True, False, False, 'adamw', .9, 120, True, 0., 0.),
            ('constant_with_inner_cosine', 3, 0., False, True, False, 'sgd', .9, 30, False, 0., .25),
            ('global_cosine', 1, 0., True, True, False, 'adamw', 0., 60, True, 0., 0.),
            ('cosine_with_global_schedule', 3, .03, True, True, True, 'adamw', .9, 11, True, 0., 0.),
            ('constant', 1, 0., True, False, False, 'sgd', .9, 6, True, .9, 0.),
            ('global_cosine', 1, 0., True, False, False, 'muon', .9, 5, True, 0., .25004),
        ]
    for schedule, n_micro, damping, ls, ema, growth_enabled, solver, b1, k, log_inner, mom, fixed in cases:
        flags = NS(inner_loop_iter=k, inner_loop_wd=.01, n_micro=n_micro,
                   gn_damping_mu=damping, log_freq=2 if p3 else 1, log_inner_steps=log_inner,
                   log_gn_quadratic=True, log_update_balance=False, gauss_newton=True,
                   optimizer_type=solver, inner_sgd_momentum=mom, log_linesearch_trials=trials,
                   single_batch_inner=True, weight_average=ema, weight_average_decay=.9,
                   linesearch=ls, fixed_step_size=fixed, normalize_step=False,
                   outer_weight_decay=0., armijo_linesearch=True, log_initial_eval=True,
                   armijo_init_step=1. if p3 else 8., armijo_beta=.5, patience=1 if p3 else 2,
                   ls_eval_batches=1, ls_reuse_lag=0, export_update_geometry=False,
                   train_dataset_batch_size=5, train_batch_growth_interval=int(growth_enabled),
                   train_batch_growth_increment=2, train_batch_max=7,
                   stop_after_first_outer_step=False, eval_freq=2, eval_steps=2, target_loss=0.,
                   save_model_freq=0, save_milestone_freq=0)
        for wd in ((0.,) if p3 else (0., .01)):
            flags.inner_loop_wd = wd
            wandb = Mock()
            configure_wandb_run(wandb.run)
            ns = dict(jax=jax, jnp=jnp, optax=optax, FLAGS=flags,
                      linearize=jax.linearize, linear_transpose=jax.linear_transpose,
                      with_sharding_constraint=lambda x, _: x, PS=lambda *x: None,
                      data_shards=1, get_gpu_memory=lambda: [0], wandb=wandb,
                      LLaMAConfigurator=NS(rng_keys=lambda: ['dropout']),
                      do_condition=False, do_accepted_gn=True, geometry_exported=False,
                      ls_reused_tokens=0, dataset=None,
                      apply_outer_decay=lambda base, updated: updated)
            for name in ('JaxRNG', 'cross_entropy_loss_and_accuracy',
                         'cross_entropy_loss_and_accuracy_with_weight_decay', 'global_norm'):
                execute([function(name, utils)], ns)
            for name in ('get_global_lr_sched', 'build_optimizer', 'microbatch_groups',
                         'weighted_microbatch_sum', 'iterative_gn_microbatch',
                         'train_step_gauss_newton', 'gn_quadratic_summary',
                         'measure_gn_quadratic', 'gn_quadratic_metrics',
                         'accepted_gn_comparison', 'microbatched_loss_fn',
                         'run_linesearch', 'pull_ls_batches_and_baseline'):
                execute([function(name)], ns)
            execute(setup, ns)
            peak = .0003 if p3 and solver != 'sgd' else .1
            lr = ns['get_global_lr_sched'](schedule, peak, 6 if p3 else 4, k, 0., 0., 0. if p3 else .005)
            ns['lr_sched'] = lr
            tx = ns['build_optimizer'](lr, b1, .95, 0. if solver == 'sgd' else 1.,
                                       0. if solver == 'sgd' else .001, solver)

            def logits(p, batch):
                w = p['params']['transformer']['h']['0']['kernel'] if solver == 'muon' else p['w']
                return jnp.sin(batch @ w)

            ns['model'] = NS(apply=lambda p, inputs, **kw: NS(logits=logits(p, inputs)))
            ce = ns['cross_entropy_loss_and_accuracy']
            ns['parallel_loss_fn'] = jax.jit(
                lambda p, batch, rng: ce(logits(p, batch['input_tokens']),
                                         batch['target_tokens'], batch['loss_masks']))
            p = {'w': jnp.linspace(-.3, .4, 12).reshape(3, 4)}
            if solver == 'muon':
                p = base
                ns.update(flatten_dict=flatten_dict, unflatten_dict=unflatten_dict,
                          train_state=NS(params=p))
                execute([assignment('muon_matrix_mask'), function('muon_matrix_norm'),
                         function('outer_update_metrics')], ns)
            st = TracedState.create(apply_fn=None, params=p, tx=tx)
            ns.update(train_state=st, inner_state=st, ema=p,
                      sharded_rng=jax.random.PRNGKey(42),
                      sharded_train_step=jax.jit(ns['train_step_gauss_newton']),
                      sharded_gn_quadratic_metrics=jax.jit(ns['gn_quadratic_metrics']))
            train_kernel = ns['sharded_train_step']
            inner_updates = []

            def record_inner(*args):
                st, key, metrics = train_kernel(*args)
                inner_updates.append(serial(dict(state=state(st), rng=key, metrics=metrics)))
                return st, key, metrics

            ns['sharded_train_step'] = record_inner
            # No mesh is needed; only host-side sharding constraints are stubbed.
            ns['jax'] = NS(**{**jax.__dict__, 'lax': NS(**{
                **jax.lax.__dict__, 'with_sharding_constraint': lambda x, _: x})})
            progress = TrainingProgress(step_offset=7, token_offset=50331648)
            stream, updates = [], []

            def pull(role):
                count = ns['solve_batch_size'] if role == 'solve' else 5
                index = len(stream)
                r = np.random.default_rng(100 + index)
                batch = dict(input_tokens=jnp.asarray(r.normal(size=(count, 2, 3)), dtype=jnp.float32),
                             target_tokens=jnp.asarray(r.integers(0, 4, size=(count, 2)), dtype=jnp.int32),
                             loss_masks=jnp.asarray([[1, 1]] * (count - 1) + [[1, 0]]))
                stream.append((role, index, count))
                progress.charge(role, batch)
                return batch, {}

            ns['pull_training_batch'] = pull
            if p3:
                execute([function('eval_step'), function('average_metrics', utils)], ns)
                heldout = [(dict(input_tokens=jnp.array(np.random.default_rng(seed).normal(
                                    size=(4, 2, 3)), dtype=jnp.float32),
                                 target_tokens=jnp.array([[1, 2], [0, 1], [1, 1], [0, 3]]),
                                 loss_masks=jnp.ones((4, 2))), {}) for seed in (1901, 1902)]
                ns.update(sharded_eval_step=jax.jit(ns['eval_step']), eval_dataset=heldout,
                          schedule_steps=6)
                reporting.setup(ns, progress)
                initial = reporting.start(ns)
            for step in range(4 if p3 else 3):
                inner_updates.clear()
                ns.update(step=step, k=flags.train_batch_growth_interval,
                          solve_batch_size=flags.train_dataset_batch_size,
                          losses=[], pending_record={})
                if p3:
                    ns['timing'].start()
                    flags.stop_after_first_outer_step = solver == 'muon' and step == 3
                    ns['do_accepted_gn'] = step % flags.log_freq == 0
                else:
                    ns['defer_wandb'] = lambda values, **kw: ns['pending_record'].update(values)
                execute([growth], ns)
                ns['single_batch_'], ns['single_dataset_metrics_'] = pull('solve')
                with redirect_stdout(io.StringIO()):
                    execute(ordinary, ns, loop=True)
                progress.complete_update()
                if p3:
                    ns['actual_solve_batch_size'] = ns['solve_batch_size']
                    inner = payloads(wandb)
                    assert len(inner) == (k if log_inner else 0)
                    rows = reporting.step(ns)
                    assert len(rows) == int(step % 2 == 0 or growth_enabled or flags.stop_after_first_outer_step)
                    if step % 2 == 0:
                        assert 'eval_loss' in rows[0]['values']
                        assert 'gn_quad/accepted_actual_improvement_solve' in rows[0]['values']
                        if ls:
                            assert 'gn_quad/accepted_actual_improvement_linesearch' in rows[0]['values']
                    updates.append(serial(dict(
                        outer=state(ns['train_state']), inner=state(ns['inner_state']),
                        ema=ns['ema'], rng=ns['sharded_rng'], scale=ns['effective_step_size'],
                        losses=ns['losses'], inner_updates=list(inner_updates),
                        rows=rows, inner_rows=inner)))
                    continue
                evaluation = ns['parallel_loss_fn'](
                    ns['ema'] if ema else ns['train_state'].params,
                    ns['single_batch_'], ns['sharded_rng'])[0]
                outer_row = progress.record(step, **{
                    **ns['metrics'], **ns['pending_record'], 'eval_loss': evaluation})
                assert outer_row['step'] == 8 + step
                updates.append(serial(dict(
                    outer=state(ns['train_state']), inner=state(ns['inner_state']),
                    ema=ns['ema'], rng=ns['sharded_rng'], scale=ns['effective_step_size'],
                    losses=ns['losses'], row=outer_row, inner_updates=list(inner_updates),
                    inner_rows=[call.args[0] for call in wandb.log.call_args_list])))
                wandb.log.reset_mock()
            if p3:
                key = str((k, schedule, n_micro, damping, ls, ema, growth_enabled, solver, b1, mom, fixed))
                results[key] = serial(dict(
                    initial=initial, terminal=reporting.finish(ns), terminal_rng=ns['sharded_rng'],
                    updates=updates, stream=stream,
                    axes=[(c.args, c.kwargs) for c in wandb.run.define_metric.call_args_list],
                    definitions=[(c.args, c.kwargs) for c in wandb.define_metric.call_args_list],
                    lr=[lr(i) for i in (0, k-1, k, k+1, 6*k-1, 6*k, 6*k+1)]))
                continue
            assert not ls or any(u['scale'] != 1. for u in updates)
            key = str((schedule, n_micro, damping, ls, ema, growth_enabled, solver, b1, wd))
            results[key] = serial(dict(updates=updates, stream=stream,
                definitions=[(c.args, c.kwargs) for c in wandb.define_metric.call_args_list],
                lr=[lr(i) for i in range(15)]))
    presets = {name: run_experiment.resolve(name, [])['flags']
               for name in run_experiment.choices()}
    if p3:
        overrides = {f'{name}-{value}': run_experiment.resolve(
            name, [f'--weight_average={value}'])['flags']
            for name in run_experiment.choices() for value in (True, False)}
        with redirect_stdout(io.StringIO()):
            cg = cg_trace(root, reporting, branch, execute, function)
        return dict(traces=results, presets=presets, overrides=overrides,
                    legacy=legacy, cg=serial(cg))
    return dict(traces=results, presets=presets, legacy=legacy)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--p3', action='store_true', help='Trace actual reporting, evaluation and CG')
    parser.add_argument('--trials', action='store_true', help='Enable verbose trial reporting')
    args = parser.parse_args()
    print(json.dumps(trace(args.root.resolve(), p3=args.p3, trials=args.trials),
                     sort_keys=True, allow_nan=False))
