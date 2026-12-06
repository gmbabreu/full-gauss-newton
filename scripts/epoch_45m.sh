#!/usr/bin/env bash
# Run from the repository root. Preview is the default.
set -euo pipefail
mode=${2:-preview}
case "$mode" in
  preview) action=(--dry-run) ;;
  run) action=() ;;
  *) echo "Expected preview or run" >&2; exit 2 ;;
esac

arm=${1:-}
case "$arm" in
  gn|gn200|gn200-constant)
    target=1
    preset=gn_adam
    batch=256
    name=g123_GNAdam
    args=(--inner_loop_iter=60 --inner_loop_lr=0.0003 --end_lr=0.00003
          --lr_sched=global_cosine --n_micro=1 --cg_n_micro=1
          --inner_loop_wd=0 --optimizer_wd=0.001)
    ;;
  adam|adam200)
    target=3
    preset=adam
    batch=128
    name=a112_AdamW
    args=(--optimizer.adamw_optimizer.lr=0.015 --optimizer.adamw_optimizer.init_lr=0.0015
          --optimizer.adamw_optimizer.end_lr=0.0015
          --optimizer.adamw_optimizer.weight_decay=0.01)
    ;;
  *) echo "Usage: bash scripts/epoch_45m.sh {gn|adam|gn200|gn200-constant|adam200} [preview|run]" >&2; exit 2 ;;
esac

checkpoint=gs://gfn-soo/checkpoints/script_runs/gn45_stage1/20261126T204955Z-92b6d6b7c1a8433a89f367b7e276e814/streaming_train_state
warmup_tokens=50331648
pool_tokens=849346560
case "$arm" in
  gn200|gn200-constant|adam200)
    # Round the first cumulative boundary to the nearest shared B256 batch.
    shared_batch_tokens=$((256 * 1024))
    pool_tokens=$(( (200000000 - warmup_tokens + shared_batch_tokens / 2) / shared_batch_tokens * shared_batch_tokens ))
    name="${name}_200Mfirst"
    ;;
esac
if [[ "$arm" == gn200-constant ]]; then
  args+=(--end_lr=0.0003 --replay_eval_batches=8)
  name="${name}_constantLR3e-4"
fi
batches=$((pool_tokens / (batch * 1024)))
total_steps=$((10 * batches))
# Decay through the entire run, including repeated passes.
if [[ "$preset" == gn_adam ]]; then
  args+=(--schedule_steps="$total_steps")
else
  args+=(--optimizer.adamw_optimizer.lr_decay_steps="$total_steps")
fi
cadence=$((8388608 / (batch * 1024)))
exec bash scripts/tpu.sh "${GFN_EPOCH_TARGET:-$target}" run "$preset" "${action[@]}" "${args[@]}" \
  --llama.base_model=45M --llama.max_position_embeddings=1024 --dtype=fp32 \
  --load_checkpoint="trainstate_params::${checkpoint}" --log_token_offset="$warmup_tokens" --log_step_offset=0 \
  --train_dataset_batch_size="$batch" --train_dataset.huggingface_dataset.repeat_first_n_batches="$batches" \
  --total_steps="$total_steps" --seed=42 --log_freq="$cadence" --eval_freq="$cadence" \
  --log_initial_eval=True --wandb_project=gfn-small-models \
  --output_dir=gs://gfn-soo/checkpoints/script_runs/gn45_stage1 \
  --notes="45M_${name}_B${batch}_epoch10_seed42"
