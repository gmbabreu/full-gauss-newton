#!/usr/bin/env python3
"""Dependency-free preset resolution and single-experiment execution."""
import json
import os
from pathlib import Path
import re
import shlex
import sys
import uuid
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent.parent
PRESETS = ROOT / 'scripts' / 'presets'
BATCH = 'train_dataset.huggingface_dataset.batch_size'
WARMUP_150M = 'trainstate_params::gs://gfn-soo/checkpoints/warmup_150m/1_0/streaming_train_state'
IDENTITY_FLAGS = {'experiment_id', 'wandb_run_id', 'resume_from', 'program'}


def choices():
    return sorted(p.stem for p in PRESETS.glob('*.json') if not p.stem.startswith('_'))


def read(name):
    return json.loads((PRESETS / (name + '.json')).read_text())


def boolean_flag(flags, key):
    # Raw --key=value overrides are strings even when the preset value is Boolean.
    value = str(flags.get(key, False)).lower()
    if value in ('true', '1', 't', 'y', 'yes'):
        return True
    if value in ('false', '0', 'f', 'n', 'no'):
        return False
    raise ValueError(f'Invalid Boolean for {key}: {value}')


def resolve(preset, overrides):
    if preset not in choices():
        raise ValueError('Choose a preset: ' + ', '.join(choices()))
    spec = read(preset)
    flags = dict(read('_common'))
    if spec['route'] == 'sweep':
        flags.update(read('_gn'))
    flags.update(read('_adamw'))
    if spec.get('inner_adam'):
        flags.update(read('_inner_adam'))
    flags.update(spec['flags'])
    explicit = {}
    for arg in overrides:
        if not re.fullmatch(r'--[A-Za-z_][A-Za-z_0-9.]*=.*', arg, re.DOTALL):
            raise ValueError('Overrides must be --flag=value: ' + repr(arg))
        key, value = arg[2:].split('=', 1)
        if key in IDENTITY_FLAGS:
            raise ValueError(key + ' is controller-owned; each run has a fresh identity. '
                             'Use explicit checkpoint-loading flags for recovery.')
        explicit[key] = value
    if 'train_dataset_batch_size' in explicit and BATCH in explicit:
        if explicit['train_dataset_batch_size'] != explicit[BATCH]:
            raise ValueError('Conflicting explicit training batch sizes')
    flags.update(explicit)
    if spec['program'] == 'EasyLM.models.llama.llama_train_gn':
        if boolean_flag(flags, 'normalize_step'):
            raise ValueError('normalize_step=True was retired. Use the legacy revision for normalized runs.')
        if ((boolean_flag(flags, 'linesearch') or flags.get('optimizer_type') == 'cg')
                and not boolean_flag(flags, 'armijo_linesearch')):
            raise ValueError('Grid search was retired. Set --armijo_linesearch=True for backtracking.')
        adaptive = flags.pop('adaptive_inner_loop', False)
        if str(adaptive).lower() not in ('false', '0'):
            raise ValueError('adaptive_inner_loop=True was retired; use a fixed inner_loop_iter')
        for key in ('gradient_accumulation_steps', 'parameter_wd', 'outer_loop_method',
                    'redo_gn', 'log_all_worker', 'ls_lambdas', 'armijo_alpha',
                    'load_llama_config', 'update_llama_config'):
            flags.pop(key, None)
        if (str(flags.get('gauss_newton', False)).lower() in ('true', '1')
                and flags.get('optimizer_type') != 'cg'):
            flags.pop('inner_loop_wd', None)
        elif spec.get('inner_adam'):
            # Preserve the prior default for the legacy prox-linear/CG route.
            flags.setdefault('inner_loop_wd', 0.01)
    uses_shared_warmup = (
        flags['llama.base_model'] == '150M' and flags['load_checkpoint'] == WARMUP_150M
        and not flags.get('cg_resume_state') and not flags.get('load_dataset_state')
    )
    if not uses_shared_warmup:
        for key in ('log_step_offset', 'log_token_offset'):
            if key not in explicit and key not in spec['flags']:
                flags.pop(key, None)
    batch = explicit.get('train_dataset_batch_size', explicit.get(BATCH,
                         flags['train_dataset_batch_size']))
    flags['train_dataset_batch_size'] = batch
    flags[BATCH] = batch
    return dict(preset=preset, program=spec['program'], route=spec['route'],
                explicit_overrides=list(overrides), flags=flags)


def make_plan(preset, overrides, run_id=None):
    plan = resolve(preset, overrides)
    run_id = run_id or (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
                        + '-' + uuid.uuid4().hex)
    plan['run_id'] = run_id
    plan['experiment_id'] = run_id + ('_0' if plan['route'] == 'sweep' else '')
    plan['flags']['experiment_id'] = plan['experiment_id']
    plan['flags']['wandb_run_id'] = ''
    plan['output_location'] = (str(plan['flags']['output_dir']).rstrip('/')
                               + '/' + plan['experiment_id'])
    return plan


def arguments(plan):
    return [f'--{key}={value}' for key, value in plan['flags'].items()]


def preview(plan):
    if plan['route'] == 'sweep':
        command = ['python', 'sweep_launcher.py', '--program=' + plan['program']]
    else:
        command = ['python', '-m', plan['program']]
    return shlex.join(command + arguments(plan))


def execute(plan):
    """Run the existing launcher's main, using its single-config input API.

    Its CLI parser treats ampersands in arbitrary strings as sweeps. Resolve
    flags here, supply one static configuration, and let main retain checkpoint
    lookup, _0 identity, and exec behavior. It appends BATCH itself, so omit that
    static flag to pass each final trainer flag exactly once.
    """
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    os.environ['PYTHONUNBUFFERED'] = '1'
    if plan['route'] == 'sweep':
        import sweep_launcher
        os.environ['SLURM_ARRAY_TASK_ID'] = '1'
        os.environ['SLURM_ARRAY_JOB_ID'] = plan['run_id']
        static = [arg for arg in arguments(plan) if not arg.startswith('--' + BATCH + '=')]
        sweep_launcher.parse_sweep_arguments = lambda args: (plan['program'], None, {}, static)
        sweep_launcher.main()
    else:
        os.execv(sys.executable, [sys.executable, '-m', plan['program']] + arguments(plan))


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--execute':
        execute(json.loads(Path(sys.argv[2]).read_text()))
    else:
        try:
            if len(sys.argv) < 2:
                raise ValueError('Choose a preset: ' + ', '.join(choices()))
            print(preview(make_plan(sys.argv[1], sys.argv[2:])))
        except ValueError as error:
            sys.exit(str(error))
