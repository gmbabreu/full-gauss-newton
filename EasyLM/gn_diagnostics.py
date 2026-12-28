import jax
import jax.numpy as jnp
from flax.traverse_util import flatten_dict
from jax import linearize, linear_transpose


@jax.jit
def update_balance_metrics(direction):
    flat = flatten_dict(direction)
    metrics = {}
    groups = {"all": [], "hidden": []}

    for path, value in flat.items():
        x = value.astype(jnp.float32)
        special = (
            path[-1] == "embedding"
            or "lm_head" in path
        )
        groups["all"].append(x)
        if not special:
            groups["hidden"].append(x)

        if x.ndim == 2:
            name = "/".join(path)
            metrics[f"update_balance/matrix_rms/{name}"] = (
                jnp.sqrt(jnp.mean(jnp.square(x)))
            )

    def cv2(variance, mean):
        # Define zero-update imbalance as zero; avoid an arbitrary epsilon.
        denominator = jnp.where(mean > 0, mean * mean, 1.0)
        return variance / denominator

    for group, leaves in groups.items():
        if not leaves:
            continue

        prefix = f"update_balance/{group}"
        count = sum(x.size for x in leaves)
        mean_abs = sum(jnp.sum(jnp.abs(x)) for x in leaves) / count
        mean_square = sum(jnp.sum(jnp.square(x)) for x in leaves) / count
        coordinate_variance = jnp.maximum(
            mean_square - mean_abs * mean_abs, 0.0
        )
        metrics[f"{prefix}/coordinate_abs_variance"] = coordinate_variance
        metrics[f"{prefix}/coordinate_abs_cv2"] = cv2(
            coordinate_variance, mean_abs
        )

        matrices = [x for x in leaves if x.ndim == 2]
        if matrices:
            norms = jnp.stack([
                jnp.sqrt(jnp.sum(jnp.square(x))) for x in matrices
            ])
            rms = jnp.stack([
                norm / jnp.sqrt(float(x.size))
                for norm, x in zip(norms, matrices)
            ])
            metrics[f"{prefix}/matrix_frobenius_variance"] = jnp.var(norms)
            metrics[f"{prefix}/matrix_rms_cv2"] = cv2(
                jnp.var(rms), jnp.mean(rms)
            )

    return metrics


def gn_quadratic_summary(direction, gradient, g_direction):
    """Predicted data-loss improvements for a raw displacement; no applied scale."""
    def dot(left, right):
        return sum(jnp.sum(x.astype(jnp.float32) * y.astype(jnp.float32))
                   for x, y in zip(jax.tree.leaves(left), jax.tree.leaves(right)))

    a = dot(gradient, direction)
    b = dot(direction, g_direction)
    finite = jnp.isfinite(a) & jnp.isfinite(b)
    positive = finite & (b > 0)
    alpha = jnp.maximum(0.0, -a / jnp.where(positive, b, 1.0))
    optimal_positive = (-0.5 * a) * alpha
    optimal = jnp.where(
        positive, optimal_positive,
        jnp.where(finite & (b == 0) & (a >= 0), 0.0, jnp.nan))
    optimal = jnp.where(jnp.isfinite(optimal), optimal, jnp.nan)
    residual = jax.tree.map(
        lambda g, gd: g.astype(jnp.float32) + gd.astype(jnp.float32),
        gradient, g_direction)
    g_norm = jnp.sqrt(dot(gradient, gradient))
    relative_residual = jnp.where(
        g_norm > 0,
        jnp.sqrt(dot(residual, residual)) / jnp.where(g_norm > 0, g_norm, 1.0),
        jnp.nan)
    return {
        'gn_quad/g_dot_d': a,
        'gn_quad/d_G_d': b,
        'gn_quad/loss_improvement': -a - 0.5 * b,
        'gn_quad/optimal_scaled_loss_improvement': optimal,
        'gn_quad/final_relative_residual': relative_residual,
    }


def measure_gn_quadratic(logits_fn, logits_loss, params0, final_params):
    """Read the final iterate against the frozen, penalty-free GN quadratic."""
    direction = jax.tree.map(lambda p, p0: p - p0, final_params, params0)
    logits0, jvp_fn = linearize(logits_fn, params0)
    grad_loss = jax.grad(logits_loss)
    logit_gradient, h_jd = jax.jvp(grad_loss, (logits0,), (jvp_fn(direction),))
    pullback = linear_transpose(jvp_fn, params0)
    gradient = pullback(logit_gradient)[0]
    g_direction = pullback(h_jd)[0]
    summary = gn_quadratic_summary(direction, gradient, g_direction)
    summary['gn_quad/inner_loss'] = logits_loss(logits0) - summary['gn_quad/loss_improvement']
    return summary


def accepted_gn_comparison(metrics, base_params, updated_params, solve_batch,
                           solve_rng, effective_step_size, microbatched_loss_fn,
                           n_micro, *, losses=None, baseline_loss=None,
                           ls_batches=None, ls_rngs=None):
    """Compare the accepted raw-direction step without consuming data or RNG."""
    alpha = float(jax.device_get(effective_step_size))
    a = metrics['gn_quad/g_dot_d']
    b = metrics['gn_quad/d_G_d']
    base_loss, _ = microbatched_loss_fn(
        base_params, solve_batch, solve_rng, n_micro)
    accepted_loss, _ = microbatched_loss_fn(
        updated_params, solve_batch, solve_rng, n_micro)

    predicted_improvement = -alpha * (a + 0.5 * alpha * b)
    actual_improvement = base_loss - accepted_loss

    # A ratio is meaningful only for a finite, appreciable predicted decrease.
    valid = (
        jnp.isfinite(predicted_improvement)
        & jnp.isfinite(actual_improvement)
        & (predicted_improvement > 1e-6)
    )
    safe_denominator = jnp.where(valid, predicted_improvement, 1.0)
    quadratic_fidelity = jnp.where(
        valid, actual_improvement / safe_denominator, jnp.nan
    )

    comparison = {
        'gn_quad/accepted_predicted_improvement': predicted_improvement,
        'gn_quad/accepted_actual_improvement_solve': actual_improvement,
        'gn_quad/quadratic_fidelity': quadratic_fidelity,
    }
    if losses is not None:
        # Compare the numeric scale, never the rounded W&B metric tag.
        candidate_loss = next((loss for scale, loss in losses
                               if float(jax.device_get(scale)) == alpha), None)
        if candidate_loss is None:
            # A fixed-step override may not have been tested by line search.
            candidate_loss = sum(microbatched_loss_fn(
                updated_params, batch, rng, n_micro)[0]
                for batch, rng in zip(ls_batches, ls_rngs)) / len(ls_batches)
        comparison['gn_quad/accepted_actual_improvement_linesearch'] = (
            baseline_loss - float(jax.device_get(candidate_loss)))
    return comparison


def count_params(params):
    non_embedding_count = 0
    total_count = 0

    for param_name, param_value in jax.tree_util.tree_leaves_with_path(params):
        total_count += jnp.prod(jnp.array(param_value.size))
        if 'embedding' not in param_name[-1].key:
            non_embedding_count += jnp.prod(jnp.array(param_value.size))

    return total_count, non_embedding_count


def print_memory_breakdown(param_count, train_batch_size):
    param_mem_gb = param_count * 4 / 1e9  # fp32 = 4 bytes
    optimizer_mem_gb = param_count * 4 * 2 / 1e9  # muon: ~2x params for momentum
    hbm_info = jax.local_devices()[0].memory_stats()
    total_hbm_gb = hbm_info.get("bytes_limit", 0) / 1e9
    used_hbm_gb = hbm_info.get("bytes_in_use", 0) / 1e9
    print(f"\n=== Memory Breakdown ===")
    print(f"  Parameters:          {param_mem_gb:.2f} GB ({param_count/1e6:.1f}M params @ fp32)")
    print(f"  Optimizer state est: {optimizer_mem_gb:.2f} GB")
    print(f"  Static total est:    {param_mem_gb + optimizer_mem_gb:.2f} GB")
    print(f"  HBM used at init:    {used_hbm_gb:.2f} GB / {total_hbm_gb:.2f} GB total")
    print(f"  HBM for activations: ~{total_hbm_gb - used_hbm_gb:.2f} GB remaining for activations")
    print(f"  Per-chip batch size: {train_batch_size // jax.device_count()}")
    print(f"========================\n")
