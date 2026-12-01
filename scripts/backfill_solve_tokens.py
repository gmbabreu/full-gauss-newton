"""Attach a warmup correction to historical gfn-soo run configs. Preview by default."""
import argparse
from collections import Counter

from run_experiment import WARMUP_150M, WARMUP_150M_TOKENS

PROJECT = 'ga2740-new-york-university/gfn-soo'
KEY = 'analysis_solve_token_offset'


def classify(run):
    cfg = run.config
    if run.id == '6gwdymdb':
        return 'skip', 'warmup run'
    if cfg.get('llama.base_model') not in ('150M', None):
        return 'skip', 'other model size'
    if cfg.get('load_checkpoint') != WARMUP_150M or cfg.get('cg_resume_state'):
        return 'review', 'other or missing checkpoint, or resumed run'
    progress = cfg.get('training_progress') or {}
    recorded = progress.get('token_offset')
    if recorded is None:
        # Compare counters from the same history row on older runs.
        rows = run.scan_history(keys=['total_tokens', 'phase_solve_tokens'], page_size=10)
        row = next(iter(rows), None)
        if row is not None:
            recorded = row['total_tokens'] - row['phase_solve_tokens']
    if recorded not in (0, WARMUP_150M_TOKENS):
        return 'review', f'unknown or unexpected recorded offset {recorded!r}'
    needed = WARMUP_150M_TOKENS - recorded
    if KEY in cfg and cfg[KEY] != needed:
        return 'review', f'existing correction {cfg[KEY]!r} conflicts with {needed}'
    if needed == 0:
        return 'skip', 'already included in history'
    if KEY in cfg:
        return 'skip', 'already annotated'
    return 'add', str(needed)


def main():
    import wandb

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true', help='write the previewed kind of correction')
    args = parser.parse_args()
    counts = Counter()
    for run in wandb.Api().runs(PROJECT):
        action, reason = classify(run)
        if action == 'add' and args.apply:
            run.config[KEY] = WARMUP_150M_TOKENS
            run.update()
            action = 'updated'
        counts[action] += 1
        print(f'{action:7} {run.id} {run.name} | {reason}', flush=True)
    print(dict(counts))


if __name__ == '__main__':
    main()
