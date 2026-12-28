"""GN and PCG line-search checks, history selection and candidate evaluation."""
import jax
import numpy as np


def validate_ls_reuse(config):
    if config.ls_reuse_lag < 0:
        raise ValueError('ls_reuse_lag must be nonnegative')
    if config.ls_reuse_lag and not (
            config.optimizer_type == 'adamw' and config.gauss_newton
            and config.single_batch_inner
            and config.linesearch and config.ls_eval_batches == 1
            and config.train_batch_growth_interval == 0
            and config.train_dataset.type == 'huggingface'
            and not config.train_dataset.huggingface_dataset.pretokenized_dataset_dir
            and not config.load_dataset_state and not config.cg_resume_state
            and config.save_model_freq == 0 and config.save_milestone_freq == 0):
        raise ValueError('LS reuse requires fresh fixed-batch raw-HF single-batch '
                         'GN-Adam, nonadaptive solve, one LS batch and no checkpoints')


def reused_ls_batch(history, current):
    """Select before eviction: current at t=0, previous until full, then lagged.

    Store independent NumPy arrays on the host, never donated device buffers.
    The selected batch is always evaluated afresh at the current parameters.
    """
    age = history.maxlen if len(history) == history.maxlen else int(bool(history))
    selected = history[0] if age == history.maxlen else history[-1] if age else current
    history.append({key: np.array(value, copy=True) for key, value in current.items()})
    return selected, age


def validate_search_flags(flags):
    if flags.normalize_step:
        raise ValueError('normalize_step=True was retired. Use the legacy revision for normalized runs.')
    # CG always evaluates candidates, even when a fixed step overrides the result.
    if (flags.linesearch or flags.optimizer_type == 'cg') and not flags.armijo_linesearch:
        raise ValueError('Grid search was retired. Set --armijo_linesearch=True for backtracking '
                         'or use the legacy revision to reproduce a grid run.')


def run_linesearch(base_params, direction, ls_batches, ls_rngs, init_step=None, *,
                   flags, microbatched_loss_fn, apply_outer_decay):
    """Backtrack on the supplied batches and keys, keeping the best tested scale."""
    losses = []
    step_size = init_step if init_step is not None else flags.armijo_init_step
    best_loss = float("inf")
    best_step_size = step_size
    patience = flags.patience
    bad = 0
    while step_size > 1e-6:
        updated_params = jax.tree_util.tree_map(
            lambda x, y: x + step_size * y, base_params, direction
        )
        updated_params = apply_outer_decay(base_params, updated_params)
        accumulated_loss = 0.0
        for batch, subrng in zip(ls_batches, ls_rngs):
            loss, _ = microbatched_loss_fn(updated_params, batch, subrng, flags.n_micro)
            accumulated_loss += loss
        average_loss = float(jax.device_get(accumulated_loss / len(ls_batches)))
        print(f"step={step_size:.6f}  loss={average_loss:.6f}")
        losses.append((step_size, average_loss))
        if average_loss < best_loss:
            best_loss = average_loss
            best_step_size = step_size
            bad = 0
        else:
            bad += 1
        if bad >= patience:
            break
        step_size *= flags.armijo_beta
    step_size = best_step_size
    print(f"Chosen step size: {step_size:.6f}\n")
    return step_size, losses
