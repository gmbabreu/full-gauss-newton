"""Learning-rate schedules and Optax transformations for the GN inner solve."""

import jax.numpy as jnp
import optax
from flax.traverse_util import flatten_dict, unflatten_dict


def get_global_lr_sched(method, lr, taylor_steps, inner_loop_iter, warmup, inner_warmup, end_lr):
    if method == 'global_cosine':
        decay_steps = taylor_steps*inner_loop_iter
        decay_steps = int(decay_steps)
        if warmup <= 1.0:
            warmup = int(warmup*decay_steps)

        if isinstance(warmup, tuple):
            warmup = int(warmup[0])

        schedule = optax.warmup_cosine_decay_schedule(
            init_value=lr*0.1,
            peak_value=lr,
            warmup_steps=warmup,
            decay_steps=decay_steps,
            end_value=end_lr,
        )
    elif method == 'cosine_with_global_schedule':
        decay_steps = taylor_steps
        decay_steps = int(decay_steps)
        if warmup <= 1.0:
            warmup = int(warmup*decay_steps)
        if isinstance(warmup, tuple):
            warmup = int(warmup[0])

        if inner_warmup <= 1.0:
            inner_warmup = int(inner_warmup*inner_loop_iter)
        if isinstance(inner_warmup, tuple):
            inner_warmup = int(inner_warmup[0])

        global_sched = optax.warmup_cosine_decay_schedule(
            init_value=lr*0.1,
            peak_value=lr,
            warmup_steps=warmup,
            decay_steps=decay_steps,
            end_value=end_lr,
        )
        schedules = []
        boundaries = []
        for step in range(taylor_steps):
            peak_lr = global_sched(step)
            inner_sched = optax.warmup_cosine_decay_schedule(
                init_value=peak_lr*0.1,
                peak_value=peak_lr,
                warmup_steps=inner_warmup,
                decay_steps=inner_loop_iter,
                end_value=end_lr,
            )
            schedules.append(inner_sched)
            # Preserve the zero boundary used by the original global schedule.
            boundaries.append(step*inner_loop_iter)

        schedule = optax.join_schedules(schedules, boundaries)

    elif method == 'constant_with_inner_cosine':
        decay_steps = taylor_steps
        decay_steps = int(decay_steps)
        if warmup <= 1.0:
            warmup = int(warmup*decay_steps)
        if isinstance(warmup, tuple):
            warmup = int(warmup[0])

        if inner_warmup <= 1.0:
            inner_warmup = int(inner_warmup*inner_loop_iter)
        if isinstance(inner_warmup, tuple):
            inner_warmup = int(inner_warmup[0])

        if warmup == 0:
            init_value = lr
        else:
            init_value = lr*0.1

        global_sched = optax.warmup_constant_schedule(
            init_value=init_value,
            peak_value=lr,
            warmup_steps=warmup,
        )
        schedules = []
        boundaries = []
        for step in range(taylor_steps):
            peak_lr = global_sched(step)
            inner_sched = optax.warmup_cosine_decay_schedule(
                init_value=peak_lr*0.1,
                peak_value=peak_lr,
                warmup_steps=inner_warmup,
                decay_steps=inner_loop_iter,
                end_value=end_lr,
            )
            schedules.append(inner_sched)
            boundaries.append((step+1)*inner_loop_iter)

        schedule = optax.join_schedules(schedules, boundaries[:-1])

    elif method == 'constant':
        schedule = optax.constant_schedule(lr)
    else:
        raise ValueError(f"Unknown global schedule method: {method}")

    return schedule


def create_param_selector(params):
    """Use AdamW for the token embedding and output head in a Muon solve."""
    adamw_keys = ('params.transformer.wte.embedding', 'params.lm_head.kernel')
    return unflatten_dict({
        name: 'adamw' if name in adamw_keys else 'muon'
        for name in flatten_dict(params, sep='.')
    }, sep='.')


def build_optimizer(lr_sched, b1, b2, grad_clip=None, wd=0.0, optimizer_type='adamw',
                    *, inner_sgd_momentum=0.0):
    if optimizer_type == 'adamw':
        if grad_clip:
            optimizer = optax.chain(
                optax.clip_by_global_norm(grad_clip),
                optax.adamw(
                    learning_rate=lr_sched,
                    b1=b1,
                    b2=b2,
                    mu_dtype=jnp.float32,
                    weight_decay=wd
                )
            )
        else:
            optimizer = optax.adamw(
                learning_rate=lr_sched,
                b1=b1,
                b2=b2,
                mu_dtype=jnp.float32,
                weight_decay=wd
            )
    elif optimizer_type == 'muon':
        adamw_chain = optax.chain(
            optax.clip_by_global_norm(grad_clip),
            optax.adamw(
                learning_rate=lr_sched,
                weight_decay=wd,
                b1=b1,
                b2=b2,
                mu_dtype=jnp.float32,
            ),
        )

        muon_chain = optax.chain(
            optax.clip_by_global_norm(grad_clip),
            optax.contrib.muon(
                learning_rate=lr_sched,
                adam_weight_decay=wd,
                adam_b1=b1,
                adam_b2=b2,
                mu_dtype=jnp.float32,
            ),
        )

        transform_dict = {
            'adamw': adamw_chain,
            'muon':   muon_chain,
        }

        optimizer = optax.multi_transform(transform_dict, create_param_selector)
    elif optimizer_type == 'sgd':
        if grad_clip:
            raise ValueError(
                "Plain SGD requires inner_clip_gradient=0"
            )
        if wd != 0.0:
            raise ValueError(
                "Plain SGD requires optimizer_wd=0"
            )
        optimizer = optax.sgd(
            learning_rate=lr_sched,
            momentum=inner_sgd_momentum,
            nesterov=False,
        )
    elif optimizer_type == 'cg':
        # CG doesn't use an optax optimizer at all -- inert placeholder
        # so tayl_solver.init(...) still produces a validly-shaped opt_state.
        optimizer = optax.set_to_zero()
    return optimizer
