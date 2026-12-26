"""Offline reporting fixtures for cleanup_trace.py --p3.

Execute the trainer's actual host blocks in the same namespace as the kernels.
Only the clock, telemetry, evaluation data and external transports are synthetic.
"""
import ast
from contextlib import nullcontext
from itertools import count
import pprint
from types import SimpleNamespace as NS
from unittest.mock import Mock

import jax
import jax.numpy as jnp
import numpy as np


def definitions(tree):
    # Preserve enclosing conditions and declaration order, including old checkouts.
    for block in ast.walk(tree):
        if isinstance(block, ast.With):
            setup = [stmt for stmt in block.body if any(
                isinstance(n, ast.Call) and ast.unparse(n.func) == 'wandb.define_metric'
                for n in ast.walk(stmt))]
            if setup:
                return setup
    raise AssertionError('Missing W&B definitions')


def payloads(wandb):
    rows = []
    for call in wandb.log.call_args_list:
        assert len(call.args) == 1 and call.kwargs == {'commit': True}
        values = call.args[0]
        types = {name: (type(v).__name__, str(getattr(v, 'dtype', '')))
                 for name, v in values.items()}
        rows.append(dict(values=values, types=types, commit=True))
    wandb.log.reset_mock()
    return rows


class Reporting:
    def __init__(self, main, execute):
        self.execute = execute
        loop = next(n for n in ast.walk(main) if isinstance(n, ast.For)
                    and ast.unparse(n.iter) == 'step_counter')
        body = next(n.body for n in ast.walk(main)
                    if isinstance(n, ast.With) and loop in n.body)
        self.initial = next(n for n in body if isinstance(n, ast.If)
                            and ast.unparse(n.test).startswith('FLAGS.log_initial_eval'))
        first = next(i for i, n in enumerate(body) if isinstance(n, ast.Assign)
                     and ast.unparse(n.targets[0]) == 'terminal_metrics')
        self.terminal = body[first:]
        self.defer = next(n for n in loop.body if isinstance(n, ast.FunctionDef)
                          and n.name == 'defer_wandb')
        first = next(i for i, n in enumerate(loop.body) if isinstance(n, ast.Expr)
                     and ast.unparse(n.value).startswith('timing.stop_train_interval('))
        last = next(i for i, n in enumerate(loop.body) if isinstance(n, ast.If)
                    and ast.unparse(n.test) == 'should_log')
        self.report = loop.body[first:last + 1]

    def setup(self, ns, progress):
        from EasyLM.training_progress import ProcessTiming
        ns.update(progress=progress, timing=ProcessTiming(clock=count().__next__),
                  get_tpu_metrics=lambda: {'tpu_hbm_capacity_usage': .125},
                  replay_ls=None, tqdm=Mock(), pprint=pprint, cg_metadata=None,
                  DatasetFactory=NS(initial_eval_iterator=lambda ds: nullcontext(iter(ds))))
        ns['wandb'].run.summary = {}
        self.execute([self.defer], ns)

    def start(self, ns):
        rng = ns['sharded_rng'].copy()
        self.execute([self.initial], ns)
        np.testing.assert_array_equal(ns['sharded_rng'], rng)
        rows = payloads(ns['wandb'])
        assert len(rows) == 1 and rows[0]['values']['step'] == 7
        return rows

    def step(self, ns):
        self.execute(self.report, ns, loop=True)
        rows = payloads(ns['wandb'])
        assert len(rows) == int(ns['should_log'])
        if rows:
            row = rows[0]['values']
            assert row['step'] == row['global_step'] == row['completed_updates'] == 8 + ns['step']
            assert row['total_tokens'] == row['cumulative_tokens']
            assert {'train_time_s', 'eval_time_s', 'update_time_s'} <= row.keys()
        return rows

    def finish(self, ns):
        self.execute(self.terminal, ns)
        assert not ns['wandb'].log.called
        summary = ns['wandb'].run.summary
        assert 'terminal_eval_loss' in summary and 'terminal_step' in summary
        return summary


def cg_trace(root, reporting, branch, execute, function):
    """Feed real compiled Jacobi and interpolated solves through the host update."""
    import sys
    sys.path.insert(0, str(root / 'tests'))
    from test_gn_jacobi_pcg import TrainerSolveTest, flags, norm
    from test_accepted_gn_comparison import State
    from EasyLM.gn_linesearch import run_linesearch
    from EasyLM.training_progress import TrainingProgress

    # Use the trainer's direction, momentum, search and logging code after solve.
    start = next(i for i, n in enumerate(branch.body) if isinstance(n, ast.Assign)
                 and ast.unparse(n.targets[0]) == 'dir')
    results = {}
    for jacobi in (True, False):
        cfg = flags(gauss_newton=True, cg_preconditioner='gn_jacobi' if jacobi else 'adam_diag',
                    cg_damping_mu=.35 if jacobi else 0., cg_interpolation_lambda=1. if jacobi else .6,
                    log_freq=2, train_batch_growth_interval=0, stop_after_first_outer_step=False,
                    eval_freq=0, eval_steps=0, save_model_freq=0, save_milestone_freq=0,
                    log_update_balance=False, normalize_step=False, outer_momentum_beta=.8,
                    armijo_linesearch=True, armijo_init_step=1., patience=1, armijo_beta=.5,
                    fixed_step_size=0.)
        case = TrainerSolveTest()
        case.setUp()
        raw, _ = case.solve(cfg, compiled=True)
        metrics = raw[-1]
        assert metrics['learning_rate'] == metrics['adamw_learning_rate']
        assert metrics['cg_gn_jacobi_probes'] == metrics['cg_gn_jacobi_gvp_count']
        progress = TrainingProgress(step_offset=7, token_offset=50331648)
        ns = dict(jax=jax, jnp=jnp, FLAGS=cfg, data_shards=1, cg_metrics=metrics,
                  train_state=State(case.params), scheduled_lambda=cfg.cg_interpolation_lambda,
                  actual_solve_batch_size=5, global_norm=norm, wandb=Mock(), do_condition=False,
                  candidate_params=raw[0], outer_prev_update={'w': jnp.array([.2, -.1])},
                  do_accepted_gn=False, baseline_loss=norm(case.params), ls_batches=[case.batch],
                  ls_rngs=[jax.random.PRNGKey(5)], apply_outer_decay=lambda p, q: q,
                  microbatched_loss_fn=lambda p, *args: (norm(p), None))
        ns['run_linesearch'] = run_linesearch
        execute([function('microbatch_groups')], ns)
        reporting.setup(ns, progress)
        updates = []
        for step in (0, 1):
            ns.update(step=step, pending_record={})
            ns['timing'].start()
            progress.charge('solve', case.batch)
            execute(branch.body[start:], ns)
            progress.complete_update()
            rows = reporting.step(ns)
            row = rows[0]['values']
            assert 'adamw_learning_rate' in row and 'cg_gn_jacobi_probes' in row
            if step == 0:
                assert ns['pending_record']['dir_norm'] == ns['pending_record']['momentum_dir_norm']
            updates.append(dict(rows=rows, params=ns['train_state'].params,
                                previous=ns['outer_prev_update'], losses=ns['losses']))
        results[cfg.cg_preconditioner] = dict(raw=raw, updates=updates)
    return results
