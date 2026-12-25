"""Exercise the trainer's host logging blocks without importing JAX or TPU code."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock


TRAINER = Path(__file__).resolve().parents[1] / 'EasyLM/models/llama/llama_train_gn.py'


def logging_blocks():
    tree = ast.parse(TRAINER.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.With):
            # Execute enclosing conditions, not just the nested define_metric calls.
            declarations = [stmt for stmt in node.body if any(
                isinstance(n, ast.Call) and ast.unparse(n.func) == 'wandb.define_metric'
                for n in ast.walk(stmt))]
            if declarations:
                setup = declarations
        if isinstance(node, ast.If) and ast.unparse(node.test) == 'FLAGS.log_inner_steps':
            block = node
    return setup, block


def execute(nodes, namespace):
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
                 str(TRAINER), 'exec'), namespace)


def emit(wandb, *, rank=0, enabled=True, count=25, outer_steps=(0, 1), gn=True):
    setup, block = logging_blocks()
    namespace = dict(
        wandb=wandb, jax=SimpleNamespace(process_index=lambda: rank, device_get=lambda x: x),
        reuse_inner=False, measure_inner=gn, inner_quad={'gn_quad/loss_improvement': 0.125},
        FLAGS=SimpleNamespace(log_inner_steps=enabled, inner_loop_iter=count,
                              gauss_newton=gn, optimizer_type='adamw'),
        metrics=dict(relative_residual=0.25, linear_model_loss=1.0,
                     gradient_norm=0.1, param_norm=2.0, gpu_memory=0,
                     learning_rate=0.01),
    )
    execute(setup, namespace)
    for step in outer_steps:
        for i in range(count):
            namespace.update(step=step, i=i)
            execute([block], namespace)
    return [call.args[0] for call in wandb.log.call_args_list]


class InnerResidualLoggingTest(unittest.TestCase):
    def test_gpu_memory_is_retained_only_for_prox_linear(self):
        for gn in (True, False):
            wandb = Mock()
            rows = emit(wandb, count=1, gn=gn)
            names = [c.args[0] for c in wandb.define_metric.call_args_list]
            self.assertEqual('inner_gpu_memory' in names, not gn)
            for row in rows:
                self.assertEqual('inner_gpu_memory' in row, not gn)
                self.assertEqual(row['inner_loss'], 1.)

    def test_loss_and_improvement_share_one_row_per_inner_step(self):
        wandb = Mock()
        rows = emit(wandb)
        self.assertEqual([row['inner_step'] for row in rows], list(range(50)))
        for row in rows:
            self.assertEqual(row['inner_loss'], 1.0)
            self.assertEqual(row['inner_quadratic_loss_improvement'], 0.125)
        for name in ('inner_loss', 'inner_quadratic_loss_improvement'):
            wandb.define_metric.assert_any_call(name, step_metric='inner_step')

    def test_each_workers_existing_run_receives_the_complete_scalar_trajectory(self):
        for rank in (0, 1, 3):
            with self.subTest(rank=rank):
                wandb = Mock()
                rows = emit(wandb, rank=rank)
                self.assertEqual(
                    [row['inner_step'] for row in rows if 'inner_relative_residual' in row],
                    [0, 9, 19, 24, 25, 34, 44, 49])
                for call in wandb.log.call_args_list:
                    if 'inner_relative_residual' in call.args[0]:
                        self.assertEqual(call.args[0]['inner_relative_residual'], 0.25)
                    self.assertEqual(call.kwargs, {'commit': True})
                wandb.define_metric.assert_any_call('inner_step', hidden=True)
                wandb.define_metric.assert_any_call(
                    'inner_relative_residual', step_metric='inner_step', hidden=False)

    def test_disabled_logging_emits_no_inner_scalars(self):
        wandb = Mock()
        emit(wandb, enabled=False)
        wandb.log.assert_not_called()

    def test_one_iteration_is_not_logged_twice(self):
        wandb = Mock()
        emit(wandb, count=1)
        self.assertEqual([c.args[0]['inner_step'] for c in wandb.log.call_args_list], [0, 1])

    def test_thousand_iterations_include_initial_point_and_every_tenth_iteration(self):
        wandb = Mock()
        rows = emit(wandb, count=1000, outer_steps=(4,))
        self.assertEqual(
            [row['inner_step'] for row in rows if 'inner_relative_residual' in row],
            [4000] + list(range(4009, 5000, 10)))


if __name__ == '__main__':
    unittest.main()
