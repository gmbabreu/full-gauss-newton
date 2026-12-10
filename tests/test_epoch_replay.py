"""CPU tests using the real HF shuffle and packer, with local variable-length documents."""
import ast
import copy
from collections import deque
from pathlib import Path
from types import SimpleNamespace

from datasets import IterableDataset
import numpy as np
import pytest

from EasyLM.data import DatasetFactory
from EasyLM.training_progress import resolve_progress
from EasyLM.training_resume import normalize_replay_defaults


class Tokenizer:
    bos_token_id = 1
    eos_token_id = 2

    def __len__(self):
        return 10000

    def encode(self, text, add_special_tokens=False):
        return list(map(int, text.split()))


@pytest.fixture
def config(monkeypatch):
    def documents():
        for i in range(200):
            yield dict(prefix=str(i), text=' '.join(str(10 * i + j) for j in range(2 + i % 6)))

    monkeypatch.setattr('EasyLM.data.load_dataset',
                        lambda *a, **kw: IterableDataset.from_generator(documents))
    config = DatasetFactory.get_default_config()
    config.text_processor.fields = '[prefix],text'
    config.huggingface_dataset.update(dict(batch_size=4, seq_length=5,
        repeat_first_n_tokens=80, shuffle_buffer_size=13))
    return config


def loader(config):
    return DatasetFactory.load_dataset(config, Tokenizer(), allow_replay=True)


def router(config):
    # Exercise the trainer's actual host-side dispatch without importing libtpu.
    path = Path(__file__).parents[1] / 'EasyLM/models/llama/llama_train_gn.py'
    tree = ast.parse(path.read_text())
    auxiliary = next(n for n in tree.body if getattr(n, 'name', '') == 'replay_linesearch_iterator')
    body = next(n.body for n in ast.walk(tree) if isinstance(getattr(n, 'body', None), list)
                and any(getattr(node, 'name', '') == 'pull_training_batch' for node in n.body))
    start = next(i for i, n in enumerate(body) if isinstance(n, ast.Assign)
                 and ast.unparse(n.targets[0]) == 'dataset_object')
    end = next(i for i, n in enumerate(body) if getattr(n, 'name', '') == 'pull_training_batch')
    wrapper = ast.parse('def make(dataset, FLAGS, progress, replay_ls): pass').body[0]
    wrapper.body = body[start:end + 1] + ast.parse('return pull_training_batch').body
    namespace = dict(copy=copy, DatasetFactory=DatasetFactory, deque=deque)
    exec(compile(ast.Module([auxiliary, wrapper], []), str(path), 'exec'), namespace)
    flags = SimpleNamespace(train_dataset=config, optimizer_type='adamw', gauss_newton=True,
        single_batch_inner=True, adaptive_inner_loop=False, train_batch_growth_interval=0,
        start_tokens=0, load_dataset_state='', cg_resume_state='', ls_reuse_lag=0,
        linesearch=True, ls_eval_batches=1, train_dataset_batch_size=4)
    progress = resolve_progress(0, 50331648)
    auxiliary = namespace['replay_linesearch_iterator'](flags, Tokenizer())
    if auxiliary is not None:
        progress.dataset_total_tokens = 0
    return namespace['make'](loader(config), flags, progress, auxiliary), progress


def test_shared_solve_prefix_and_uninterrupted_line_search(config):
    adam_config = copy.deepcopy(config)
    adam_config.huggingface_dataset.update(dict(batch_size=2))
    adam = iter(loader(adam_config))
    pull, progress = router(config)
    config.huggingface_dataset.update(dict(shuffle_seed=43, repeat_first_n_tokens=0))
    fresh = iter(loader(config))
    first_pass = []
    for i in range(12):
        solve, meta = pull('solve')
        halves = [next(adam)[0], next(adam)[0]]
        if i < 4:
            first_pass.append(solve)
        ls, _ = pull('linesearch')
        expected_ls, _ = next(fresh)
        for key in solve:
            np.testing.assert_array_equal(solve[key], first_pass[i % 4][key])
            np.testing.assert_array_equal(solve[key], np.concatenate([b[key] for b in halves]))
            np.testing.assert_array_equal(ls[key], expected_ls[key])
        assert meta['unique_solve_tokens'] == min(i + 1, 4) * 20
        assert meta['replay_completed_epochs'] == (i + 1) // 4
        assert progress.cumulative_tokens == 50331648 + 20 * (i + 1)
        assert progress.dataset_total_tokens == 40 * (i + 1)


def test_disabled_keeps_one_iterator(config):
    config.huggingface_dataset.repeat_first_n_tokens = 0
    pull, _ = router(config)
    baseline = iter(loader(config))
    for role in ('solve', 'linesearch') * 5:
        batch, meta = pull(role)
        expected, expected_meta = next(baseline)
        assert meta == expected_meta
        for key in batch:
            np.testing.assert_array_equal(batch[key], expected[key])


@pytest.mark.parametrize('count', [3, 4, 5])
def test_packed_snapshot_across_wrap(config, count):
    dataset = loader(config)
    it = iter(dataset)
    for _ in range(count):
        next(it)
    restored = loader(config)
    restored.load_state_dict(dataset.get_state_dict())
    other = iter(restored)
    for _ in range(6):
        batch, meta = next(it)
        expected, expected_meta = next(other)
        assert meta == expected_meta
        for key in batch:
            np.testing.assert_array_equal(batch[key], expected[key])


def test_old_resume_defaults():
    old = dict(train_dataset={'huggingface_dataset': {}}, eval_dataset={'huggingface_dataset': {}})
    current = copy.deepcopy(old)
    for dataset in current.values():
        dataset['huggingface_dataset']['repeat_first_n_tokens'] = 0
    assert normalize_replay_defaults(old) == current
    current['train_dataset']['huggingface_dataset']['repeat_first_n_tokens'] = 4
    assert normalize_replay_defaults(old) != normalize_replay_defaults(current)


@pytest.mark.parametrize('budget', [1, 7, 23])
def test_exact_token_budget_across_batch_and_resume(config, budget):
    config.huggingface_dataset.always_start_with_bos = False
    config.huggingface_dataset.repeat_first_n_tokens = 0
    baseline = iter(loader(config))
    batches = [next(baseline)[0] for _ in range(2)]
    config.huggingface_dataset.repeat_first_n_tokens = budget
    dataset = loader(config)
    replay = iter(dataset)
    for step in range(3):
        batch, meta = next(replay)
        for key in batch:
            prefix = np.concatenate([b[key].ravel() for b in batches])[:budget]
            expected = prefix[np.arange(step * 20, (step + 1) * 20) % budget]
            np.testing.assert_array_equal(batch[key].ravel(), expected)
        assert meta['replay_next_token_index'] == (step + 1) * 20 % budget
        snapshot = dataset.get_state_dict()
        dataset = loader(config)
        dataset.load_state_dict(snapshot)
        replay = iter(dataset)
