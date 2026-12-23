"""Compare two offline traces from cleanup_trace.py.

Historical WD=0.01 changes only the penalty-bearing surrogate and its derived
perplexity. Removing the dynamic add-zero expression can also change those
reporting scalars by FP32 roundoff at WD=0; all other values must match exactly.
"""
import ast
import json
from pathlib import Path


SURROGATE = {'inner_loss', 'linear_model_loss', 'perplexity'}
REMOVED = {'adaptive_inner_loop', 'gradient_accumulation_steps', 'parameter_wd',
           'outer_loop_method', 'redo_gn', 'log_all_worker', 'ls_lambdas',
           'armijo_alpha', 'load_llama_config', 'update_llama_config'}


def differences(a, b, path=()):
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), path
        for key in a:
            yield from differences(a[key], b[key], (*path, key))
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            yield from differences(x, y, (*path, i))
    elif type(a) != type(b) or a != b:
        yield path, a, b


def compare(baseline, candidate):
    assert baseline['legacy'] == candidate['legacy'], 'Legacy or Muon behavior changed'
    assert baseline['traces'].keys() == candidate['traces'].keys()
    maximum = {key: 0. for key in SURROGATE}
    for key, run in candidate['traces'].items():
        wd0 = str((*ast.literal_eval(key)[:-1], 0.))
        for path, old, new in differences(baseline['traces'][wd0], run):
            assert path[-1] in SURROGATE, (key, path, old, new)
            delta = abs(old - new)
            # Permit only FP32 roundoff in the authorized surrogate fields.
            assert delta <= 1e-6, (key, path, old, new)
            maximum[path[-1]] = max(maximum[path[-1]], delta)
        for path, old, new in differences(baseline['traces'][key], run):
            assert path[-1] in SURROGATE, (key, path, old, new)
    assert baseline['presets'].keys() == candidate['presets'].keys()
    for name, values in baseline['presets'].items():
        expected = dict(values)
        if name != 'adam':
            for key in REMOVED:
                expected.pop(key, None)
            if name.startswith('gn_'):
                expected.pop('inner_loop_wd', None)
        assert expected == candidate['presets'][name], name
    print('Muon, prox-linear and layerwise traces: exact')
    print(f"{len(candidate['traces'])} trajectory comparisons: all unaffected values exact")
    print(f"{len(candidate['presets'])} resolved presets: retained values exact")
    print('Max WD=0 surrogate roundoff:', maximum)


def compare_p3(baseline, candidate, trials):
    """Project only explicitly retired fields from public history rows."""
    outer = {'accuracy', 'perplexity', 'gpu_memory', 'linear_model_loss'}
    aliases = {'learning_rate': 'adamw_learning_rate',
               'cg_gn_jacobi_gvp_count': 'cg_gn_jacobi_probes',
               'momentum_dir_norm': 'dir_norm'}
    dropped = {}

    def remove(row, keys):
        for name in keys & row['values'].keys():
            row['values'].pop(name)
            row['types'].pop(name)
            dropped[name] = dropped.get(name, 0) + 1

    updates = inner = evals = 0
    for run in baseline['traces'].values():
        definitions = run['definitions']
        definitions.remove([['inner_gpu_memory'], {'step_metric': 'inner_step'}])
        for update in run['updates']:
            updates += 1
            inner += len(update['inner_updates'])
            for row in update['rows']:
                evals += int('eval_loss' in row['values'])
                remove(row, outer)
                if not trials:
                    remove(row, {k for k in row['values'] if k.startswith('ls_loss_improvement_')})
            for row in update['inner_rows']:
                remove(row, {'inner_gpu_memory'})
    for run in baseline['cg'].values():
        for update in run['updates']:
            for row in update['rows']:
                values = row['values']
                for alias, retained in aliases.items():
                    if alias in values:
                        assert values[alias] == values[retained], alias
                remove(row, outer | aliases.keys())
    assert outer | aliases.keys() | {'inner_gpu_memory'} <= dropped.keys()
    # No surrogate tolerance here. The serialized traces include row types,
    # timing from a deterministic clock, optimizer slots and actual gradients.
    diff = next(differences(baseline, candidate), None)
    assert diff is None, diff
    print(f'{updates} iterative outer updates, {inner} inner updates, {evals} scheduled evaluations')
    print(f"{len(baseline['cg'])} CG cases, {len(baseline['presets'])} presets and "
          f"{len(baseline['overrides'])} EMA overrides")
    print('Maximum absolute difference across retained deterministic values: 0')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--p3', action='store_true')
    parser.add_argument('--trials', action='store_true')
    args = parser.parse_args()
    before, after = (json.loads(p.read_text()) for p in (args.baseline, args.candidate))
    if args.p3:
        compare_p3(before, after, args.trials)
    else:
        compare(before, after)
