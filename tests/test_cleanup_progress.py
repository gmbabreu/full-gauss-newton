from types import SimpleNamespace
from unittest.mock import Mock
import unittest

from EasyLM.training_progress import TrainingProgress, configure_wandb_run


class CleanupProgressTest(unittest.TestCase):
    def test_offset_step_and_existing_axes(self):
        progress = TrainingProgress(step_offset=7, token_offset=50331648)
        progress.charge('solve', {'input_tokens': SimpleNamespace(size=262144)})
        progress.charge('linesearch', {'input_tokens': SimpleNamespace(size=262144)})
        progress.complete_update()
        row = TrainingProgress.from_state_dict(progress.state_dict()).record(0)
        self.assertEqual(row['step'], 8)
        self.assertEqual(row['step'], row['completed_updates'])
        self.assertEqual(row['step'], row['global_step'])
        self.assertEqual(row['total_tokens'], 50593792)
        self.assertEqual(row['total_tokens'], row['cumulative_tokens'])
        run = Mock()
        configure_wandb_run(run)
        run.define_metric.assert_any_call('step', hidden=True)
        run.define_metric.assert_any_call('*', step_metric='total_tokens')
