#!/usr/bin/env bash
# Usage: bash scripts/sgd_45m.sh TARGET sgd|adam|noema preview|run [peak_lr] [steps]
set -euo pipefail
cd "$(dirname "$0")/.."
target=${1:?provide TPU target}
method=${2:?choose sgd, adam or noema}
opt=adamw
b1=0.9
case "$method" in
  sgd) opt=sgd; peak=0.1 ;;
  adam) peak=0.01 ;;
  noema) peak=0.01; b1=0.0 ;;
  *) exit 2 ;;
esac
case "${3:-}" in
  preview) mode=(--dry-run) ;;
  run) mode=() ;;
  *) echo "Choose preview or run" >&2; exit 2 ;;
esac
peak=${4:-$peak}
steps=${5:-6480}
[[ $steps =~ ^[1-9][0-9]*$ ]] && (( steps <= 6480 )) || exit 2
low=$(python3 -c 'import sys, math
x=float(sys.argv[1])
if not (math.isfinite(x) and x > 0): sys.exit(2)
print(x/10)' "$peak")
root=gs://gfn-soo/checkpoints/script_runs/gn45_stage1
ckpt=$root/20261126T204955Z-92b6d6b7c1a8433a89f367b7e276e814/streaming_train_state
# The adam preset selects llama_train. optimizer.type selects the actual update.
bash scripts/tpu.sh "$target" run adam "${mode[@]}" \
  --llama.base_model=45M --llama.max_position_embeddings=1024 \
  --load_checkpoint="trainstate_params::$ckpt" --output_dir="$root" \
  --log_step_offset=0 --log_token_offset=50331648 --seed=42 \
  --train_dataset_batch_size=128 --total_steps="$steps" \
  --log_freq=32 --eval_freq=32 --eval_steps=50 --log_initial_eval=True \
  --optimizer.type="$opt" --optimizer.adamw_optimizer.lr="$peak" \
  --optimizer.adamw_optimizer.init_lr="$low" --optimizer.adamw_optimizer.end_lr="$low" \
  --optimizer.adamw_optimizer.lr_warmup_steps=10 --optimizer.adamw_optimizer.lr_decay_steps=11456 \
  --optimizer.adamw_optimizer.weight_decay=0.001 --optimizer.adamw_optimizer.clip_gradient=1.0 \
  --optimizer.adamw_optimizer.b1="$b1" --optimizer.adamw_optimizer.b2=0.99 \
  --wandb_project=gfn-small-models --notes="45M_${method}_B128_lr${peak}_steps${steps}_seed42"
