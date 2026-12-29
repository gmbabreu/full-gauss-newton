"""Matrix-free PCG step for the sampled Gauss–Newton quadratic."""
import math
import numbers

import jax
import jax.numpy as jnp
from jax import linearize, linear_transpose
from jax.scipy.sparse.linalg import cg
from jax.sharding import PartitionSpec as PS

from EasyLM import cg_resume
from EasyLM.gn_diagnostics import gn_quadratic_summary
from EasyLM.jax_utils import (
    JaxRNG, cross_entropy_loss_and_accuracy_with_weight_decay,
    global_norm, with_sharding_constraint,
)
from EasyLM.pcg import estimate_gn_diagonal, gn_jacobi_preconditioner


def validate_cg_preconditioner(flags):
    """Reject combinations outside the fixed damped GN Jacobi system."""
    if flags.cg_preconditioner not in ('adam_diag', 'gn_jacobi'):
        raise ValueError('cg_preconditioner must be adam_diag or gn_jacobi')
    if not math.isfinite(flags.cg_damping_mu) or flags.cg_damping_mu < 0:
        raise ValueError('cg_damping_mu must be finite and nonnegative')
    probes = flags.cg_gn_jacobi_probes
    if isinstance(probes, bool) or not isinstance(probes, numbers.Integral) or probes <= 0:
        raise ValueError('cg_gn_jacobi_probes must be a positive integer')
    if flags.cg_preconditioner == 'adam_diag':
        if flags.cg_damping_mu != 0:
            raise ValueError('cg_damping_mu requires cg_preconditioner=gn_jacobi')
        return
    if flags.optimizer_type != 'cg':
        raise ValueError('gn_jacobi requires optimizer_type=cg')
    if flags.cg_damping_mu <= 0:
        raise ValueError('gn_jacobi requires positive finite cg_damping_mu')
    if (flags.cg_interpolation_lambda != 1
            or flags.cg_lambda_batch_denominator != 0
            or flags.cg_lambda_final != -1 or flags.cg_lambda_ramp_steps != 0):
        raise ValueError('gn_jacobi requires fixed cg_interpolation_lambda=1 and disabled schedules')
    if flags.optimizer.adamw_optimizer.b1 != 0:
        raise ValueError('gn_jacobi requires nested Adam b1=0')
    if flags.condition_log:
        raise ValueError('condition_log is not supported with gn_jacobi')


def validate_cg_flags(flags):
    validate_cg_preconditioner(flags)
    cg_resume.validate_batch_lambda(
        flags.cg_lambda_batch_denominator, flags.optimizer_type,
        flags.cg_lambda_final, flags.cg_lambda_ramp_steps,
        max(flags.train_dataset_batch_size,
            flags.train_batch_max if flags.train_batch_growth_interval > 0 else 0,
            flags.train_dataset.huggingface_dataset.batch_size))
    lambda_schedule_enabled = (
        flags.cg_lambda_final != -1.0 or flags.cg_lambda_ramp_steps != 0)
    if flags.optimizer_type != 'cg' and lambda_schedule_enabled:
        raise ValueError("CG lambda scheduling is only available for optimizer_type='cg'")
    if flags.optimizer_type == 'cg':
        if not 0.0 <= flags.cg_interpolation_lambda <= 1.0:
            raise ValueError("cg_interpolation_lambda must be in [0, 1]")
        if flags.cg_lambda_final != -1.0:
            if not 0.0 <= flags.cg_lambda_final <= 1.0:
                raise ValueError("cg_lambda_final must be in [0, 1]")
            if flags.cg_lambda_ramp_steps <= 0:
                raise ValueError("cg_lambda_ramp_steps must be positive when a final lambda is set")
        elif flags.cg_lambda_ramp_steps != 0:
            raise ValueError("cg_lambda_ramp_steps requires cg_lambda_final")


def jacobi_cg_with_history(A, b, *, x0, tol, atol, maxiter, M, mu):
    """PCG for A = G + mu I, b = -g. History includes the warm start."""
    def dot(u, v):
        return sum(jnp.vdot(x, y, precision=jax.lax.Precision.HIGHEST)
                   for x, y in zip(jax.tree.leaves(u), jax.tree.leaves(v)))

    def axpy(x, a, y):
        return jax.tree.map(lambda u, v: u + a * v, x, y)

    b2 = dot(b, b)
    limit = jnp.maximum(jnp.square(tol) * b2, jnp.square(atol))

    def record(x, r, p, rho, i, history):
        # r = b - A x, so the damped decrease is x^T (b + r) / 2.
        rr = dot(r, r)
        damped = 0.5 * dot(x, axpy(b, 1, r))
        gain = damped + 0.5 * mu * dot(x, x)
        relative = jnp.sqrt(rr) / (jnp.sqrt(b2) + 1e-12)
        row = jnp.stack((gain, damped, relative))
        return x, r, p, rho, i, rr, history.at[i].set(row)

    def cond(state):
        _, _, _, _, i, rr, _ = state
        return (rr > limit) & (i < maxiter)

    def body(state):
        x, r, p, rho, i, _, history = state
        Ap = A(p)
        alpha = rho / dot(p, Ap)
        x = axpy(x, alpha, p)
        r = axpy(r, -alpha, Ap)
        z = M(r)
        new_rho = dot(r, z)
        p = axpy(z, new_rho / rho, p)
        return record(x, r, p, new_rho, i + 1, history)

    r = jax.tree.map(jnp.subtract, b, A(x0))
    z = M(r)
    history = jnp.zeros((maxiter + 1, 3), dtype=b2.dtype)
    initial = record(x0, r, z, dot(r, z), 0, history)
    x, _, _, _, count, _, history = jax.lax.while_loop(cond, body, initial)
    return x, (count, history)


def build_train_step_cg(model, FLAGS, data_shards, adamw_lr_schedule, *,
                        microbatch_groups, weighted_microbatch_sum, get_gpu_memory):
    """Bind trainer dependencies before the caller shards the step."""
    def train_step_cg(
        params0,          # base parameters θ_0 for this outer step
        first_moment,     # persistent Adam first moment m_{t-1}
        second_moment,    # persistent Adam second moment s_{t-1}
        cg_x0,            # warm-start for CG (previous parameter-space solution)
        adam_step,        # outer step count, used for bias correction
        outer_step,       # same counter, used for the LR schedule
        rng,
        batch,
        wd,
        scheduled_lambda,
    ):
        rng_generator = JaxRNG(rng)
        batch_ = with_sharding_constraint(batch, PS(('dp', 'fsdp')))

        # Partition by per-device rows. Unequal groups have distinct static slice
        # sizes, while every global slice remains evenly data-sharded.
        batch_size = batch_['input_tokens'].shape[0]
        _, groups = microbatch_groups(batch_size, FLAGS.n_micro, data_shards)

        def gradient_contribution(mb):
            def f_mb(p):
                return model.apply(p, mb['input_tokens'], deterministic=True).logits

            def scalar_loss_mb(logits):
                return cross_entropy_loss_and_accuracy_with_weight_decay(
                    logits, mb['target_tokens'], params0, params0,
                    mb['loss_masks'], weight_decay=wd)[0]

            logits0_mb, jvp_fn_mb = linearize(f_mb, params0)
            # Reuse the solve-batch forward pass for Q(0).
            loss0_mb, g0_mb = jax.value_and_grad(scalar_loss_mb)(logits0_mb)
            return loss0_mb, linear_transpose(jvp_fn_mb, params0)(g0_mb)[0]

        loss0, b_param = weighted_microbatch_sum(
            batch_, groups, gradient_contribution,
            (jnp.float32(0), jax.tree.map(jnp.zeros_like, params0)))

        # ── Adam EMA updates ──────────────────────────────────────────
        #
        # Both moments are updated once per outer step  using the full-batch gradient b_param
        # The bias-corrected moments are used to construct the CG right-hand side and the Adam diagonal preconditioner.
        new_adam_step = adam_step + 1
        adam_lr = adamw_lr_schedule(outer_step)

        # First moment: exponential moving average of b_param (the gradient).
        new_first_moment = jax.tree_util.tree_map(
            lambda m, g: FLAGS.optimizer.adamw_optimizer.b1 * m
            + (1.0 - FLAGS.optimizer.adamw_optimizer.b1) * g,
            first_moment,
            b_param,
        )

        # Second moment: exponential moving average of b_param^2 (the gradient variance).
        new_second_moment = jax.tree_util.tree_map(
            lambda s, g: FLAGS.optimizer.adamw_optimizer.b2 * s
            + (1.0 - FLAGS.optimizer.adamw_optimizer.b2) * jnp.square(g),
            second_moment,
            b_param,
        )

        # Bias corrections for Adam: account for the zero-initialization of moments.
        beta1_correction = 1.0 - jnp.power(
            jnp.asarray(FLAGS.optimizer.adamw_optimizer.b1, dtype=jnp.float32),
            new_adam_step,
        )
        beta2_correction = 1.0 - jnp.power(
            jnp.asarray(FLAGS.optimizer.adamw_optimizer.b2, dtype=jnp.float32),
            new_adam_step,
        )

        # ── build the CG right-hand side ─────────────────────────────
        # Build the Adam-based CG RHS: -m_hat_t.
        rhs = jax.tree_util.tree_map(
            lambda m: -m / beta1_correction,
            new_first_moment,
        )


        adam_eps = jnp.asarray(1e-8, dtype=jnp.float32)

        interpolation_lambda = jnp.asarray(scheduled_lambda, dtype=jnp.float32)

        # Protect against division by zero at the first warmup step.
        safe_adam_lr = jnp.maximum(
            adam_lr,
            jnp.asarray(1e-12, dtype=jnp.float32),
        )

        # ── Adam Interpolation ────────────────────────────
        #
        # The interpolated operator is A_t(v) = λG + (1-λ)/η * D_t, where:
        #   G   = J^T H J   (Gauss-Newton curvature)
        #   D_t = diag(sqrt(s_hat_t) + eps)   (Adam second-moment diagonal)
        def apply_D_inv(tree):
            """
            Apply the inverse Adam diagonal D_t^{-1} elementwise:

                D_t = sqrt(s_hat_t) + eps

                D_t^{-1} v = v / (sqrt(s_hat_t) + eps).

            The diagonal is never materialized; the operation is applied lazily
            to the parameter pytree.
            """
            return jax.tree_util.tree_map(
                lambda value, second_moment: (
                    value / (
                        jnp.sqrt(second_moment / beta2_correction)
                        + adam_eps
                    )
                ),
                tree,
                new_second_moment,
            )

        def apply_G(v):
            """Apply the weighted full-batch Gauss--Newton operator."""
            def curvature_contribution(mb):
                def f_mb(p):
                    return model.apply(p, mb['input_tokens'], deterministic=True).logits

                def scalar_loss_mb(logits):
                    return cross_entropy_loss_and_accuracy_with_weight_decay(
                        logits, mb['target_tokens'], params0, params0,
                        mb['loss_masks'], weight_decay=wd)[0]

                logits0_mb, jvp_fn_mb = linearize(f_mb, params0)
                grad_loss = jax.grad(scalar_loss_mb)
                jt_fn_mb = linear_transpose(jvp_fn_mb, params0)
                logits_v_mb = jvp_fn_mb(v)
                _, hv_mb = jax.jvp(grad_loss, (logits0_mb,), (logits_v_mb,))
                return jt_fn_mb(hv_mb)[0]

            return weighted_microbatch_sum(
                batch_, groups, curvature_contribution,
                jax.tree.map(jnp.zeros_like, params0))

        # ── CG operator Av ────────────────────────────────
        # Av(v) computes A_t(v) = λ G v + (1-λ)/η D_t v.
        # CG calls this repeatedly to solve A_t x = rhs.
        def Av(v):
            Gv_param = apply_G(v)
            # Add the Adam diagonal contribution: (1-λ)/η * I
            return jax.tree_util.tree_map(
                lambda gv, vi, second_moment: (
                    interpolation_lambda * gv
                    + (
                        (1.0 - interpolation_lambda)
                        / safe_adam_lr
                    )
                    * (
                        jnp.sqrt(second_moment / beta2_correction)
                        + adam_eps
                    )
                    * vi
                ),
                Gv_param,
                v,
                new_second_moment,
            )

        apply_preconditioner = apply_D_inv
        if FLAGS.cg_preconditioner == 'gn_jacobi':
            # Derive probes without consuming the training RNG stream. Estimate
            # raw G once, outside CG; damping is added after batch reduction.
            probe_rng = jax.random.fold_in(rng, 0x474E4A)
            diagonal = estimate_gn_diagonal(
                apply_G, params0, probe_rng, FLAGS.cg_gn_jacobi_probes)
            apply_preconditioner = gn_jacobi_preconditioner(
                diagonal, FLAGS.cg_damping_mu)
            rhs = jax.tree.map(lambda g: -g, b_param)

            def Av(v):
                return jax.tree.map(
                    lambda gv, vi: gv + FLAGS.cg_damping_mu * vi,
                    apply_G(v), v)

        # Solve with the fixed inverse preconditioner selected above. The
        # default uses Adam interpolation; Jacobi uses (G + mu I)x = -g.
        cg_kwargs = dict(
            x0=cg_x0,
            tol=FLAGS.cg_tol,
            atol=FLAGS.cg_atol,
            maxiter=FLAGS.cg_maxiter,
            M=apply_preconditioner,
        )

        history = None
        if FLAGS.cg_preconditioner == 'gn_jacobi' and FLAGS.log_inner_steps:
            x, history = jacobi_cg_with_history(Av, rhs, mu=FLAGS.cg_damping_mu, **cg_kwargs)
        else:
            x, _ = cg(Av, rhs, **cg_kwargs)

        # Compute residual for logging
        # relative_residual = ||A x - rhs|| / ||rhs||
        residual = jax.tree_util.tree_map(
            lambda ax, rhs_leaf: ax - rhs_leaf,
            Av(x),
            rhs,
        )

        residual_norm = global_norm(residual)
        rhs_norm = global_norm(rhs)
        relative_residual = residual_norm / (rhs_norm + 1e-12)

        # ── Apply update with decoupled weight decay ──────────────────
        #
        # Full parameter update:
        #   θ_new = θ_0 + x - adam_fraction * η * λ_wd * θ_0
        # where adam_fraction = (1 - λ) scales the AdamW weight decay by how
        # much of the operator is the Adam diagonal (vs the GN term).
        adam_fraction = 1.0 - interpolation_lambda
        weight_decay = jnp.asarray(
            FLAGS.optimizer.adamw_optimizer.weight_decay,
            dtype=jnp.float32,
        )
        if FLAGS.cg_preconditioner == 'gn_jacobi':
            new_params = jax.tree.map(lambda p, update: p + update, params0, x)
        else:
            # Fused update and decoupled decay for the legacy Adam path.
            new_params = jax.tree_util.tree_map(
                lambda p, update: p
                + update
                - adam_fraction * adam_lr * weight_decay * p,
                params0,
                x,
            )

        # ── Collect metrics ──────────────────────────────────────────
        metrics = {
            'linear_model_loss': jnp.float32(0.0),
            'gradient_norm': residual_norm,
            'param_norm': global_norm(new_params),
            'gpu_memory': get_gpu_memory()[0],
            'learning_rate': adam_lr,
            'adamw_learning_rate': adam_lr,
            'adamw_weight_decay': weight_decay,
            'b_norm': rhs_norm,
            'relative_residual': relative_residual,
            'accuracy': jnp.int32(0),
            'perplexity': jnp.float32(0.0),
            'adam_step': new_adam_step,
            'cg_lambda_scheduled': scheduled_lambda,
            'cg_lambda_effective': interpolation_lambda,
        }
        if FLAGS.cg_preconditioner == 'adam_diag':
            metrics['cg_relative_damping'] = jnp.where(
                interpolation_lambda > 0.0,
                (1.0 - interpolation_lambda) /
                (safe_adam_lr * interpolation_lambda),
                jnp.asarray(jnp.nan, dtype=jnp.float32))

        metrics.update({
            'cg_damping_mu': jnp.asarray(FLAGS.cg_damping_mu, dtype=jnp.float32),
            'cg_gn_jacobi_probes': jnp.int32(
                FLAGS.cg_gn_jacobi_probes if FLAGS.cg_preconditioner == 'gn_jacobi' else 0),
            'cg_gn_jacobi_gvp_count': jnp.int32(
                FLAGS.cg_gn_jacobi_probes if FLAGS.cg_preconditioner == 'gn_jacobi' else 0),
        })

        if history is not None:
            metrics['_cg_inner'] = (loss0, *history)

        if FLAGS.log_gn_quadratic:
            def measure_candidate():
                # Measure the rounded, decayed candidate against pure data loss.
                d = jax.tree.map(lambda p, p0: p - p0, new_params, params0)
                summary = gn_quadratic_summary(d, b_param, apply_G(d))
                summary['gn_quad/inner_loss'] = loss0 - summary['gn_quad/loss_improvement']
                return summary

            diagnostic_metrics = jax.lax.cond(
                outer_step % FLAGS.log_freq == 0,
                measure_candidate,
                lambda: {f'gn_quad/{name}': jnp.float32(jnp.nan) for name in (
                    'g_dot_d', 'd_G_d', 'loss_improvement', 'inner_loss',
                    'optimal_scaled_loss_improvement', 'final_relative_residual')},
            )
            metrics.update(diagnostic_metrics)

        return (
            new_params,
            new_first_moment,
            new_second_moment,
            x,              # returned for warm-starting next outer step's CG
            new_adam_step,
            rng_generator(),
            metrics,
        )

    return train_step_cg
