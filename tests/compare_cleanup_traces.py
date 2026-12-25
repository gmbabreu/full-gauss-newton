"""Compare two offline traces from cleanup_trace.py.

Historical WD=0.01 changes only the penalty-bearing surrogate and its derived
perplexity. Removing the dynamic add-zero expression can also change those
reporting scalars by FP32 roundoff at WD=0; all other values must match exactly.
"""
import ast
import json
from pathlib import Path
import sys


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


if __name__ == '__main__':
    compare(*[json.loads(Path(path).read_text()) for path in sys.argv[1:]])
