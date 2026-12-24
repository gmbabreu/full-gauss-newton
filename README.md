# The Potential of Second-Order Optimization for LLMs: A Study with Full Gauss-Newton

This repository accompanies the paper **“[The Potential of Second-Order Optimization for LLMs: A Study with Full Gauss-Newton](https://arxiv.org/abs/2510.09378)” (Abreu et al., 2025)**. It builds off of the [EasyLM](https://github.com/young-geng/EasyLM) framework to support full **Gauss–Newton (GN)** preconditioning, as well as a prox-linear variant, to study the performance limits of second-order optimization in transformer-based language models.

---

## Repository Structure

We build directly on top of the EasyLM codebase. Files marked with `(*)` were modified from the EasyLM repo, and those with `(+)` were added for this project.

```text
EasyLM/
├── data.py (*)                         # Modified to handle option for pretokenized dataset
├── gcs_utils.py (+)                   # Utilities for checkpoint/data storage
├── jax_utils.py (*)                   # Additional JAX/training utilities
├── models/llama/
│   ├── llama_model.py (*)             # Added configs for 45M and 150M models
│   ├── llama_train.py (*)             # Baseline training: AdamW, Muon, SOAP
│   ├── llama_train_gn.py (+)          # Full GN and GN-prox-linear methods
├── optimizers.py (*)                  # Modified to include additional baselines
├── pretokenize.py (+)                 # Data preprocessing and tokenization
templates/
├── adam-template.sbatch (+)           # SLURM template for baseline optimizers
├── gn-template.sbatch (+)             # SLURM template for GN runs
scripts/run_experiment.py (+)           # Resolve and preview an experiment preset
sweep_launcher.py (+)                  # Sweep launcher for hyperparameter tuning
```

---

## Training Scripts

| Script | Function |
|---|---|
| `llama_train.py` | Runs baseline optimizers (AdamW, Muon, SOAP). |
| `llama_train_gn.py` | Runs full Gauss–Newton (GN) and GN-prox-linear methods. |

---
### How full GN works

The iterative solver (`train_step_gauss_newton`) and PCG (`train_step_cg`) use
matrix-free Gauss–Newton products. The trainer forms a proposal, evaluates
candidate step sizes on the line-search batch when search is enabled, and
applies the accepted update. The raw proposal and the accepted parameters
serve different roles in the next solve.

## Installation

Clone the repository and install the required dependencies:

```bash
git clone https://github.com/gmbabreu/full-gauss-newton.git
cd full-gauss-newton

pip install "setuptools<68"
pip install --upgrade "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html

pip install \
    transformers==4.40.0 \
    datasets==3.0.0 \
    fsspec==2024.6.1 \
    gcsfs==2024.6.1 \
    flax optax tensorflow mlxu tqdm wandb einops
```

For GPU-only setups, install the appropriate CUDA-enabled JAX version instead of the TPU build.

Set the repository root in your Python path:

```bash
export PYTHONPATH="${PWD}:$PYTHONPATH"
```

---

## Dataset Preparation

Experiments in the paper use the **C4 dataset**.

The codebase supports either:

- Streaming datasets directly from HuggingFace
- Pretokenized datasets generated with `pretokenize.py`

Example streaming dataset configuration:

```bash
--train_dataset.type='huggingface' \
--train_dataset.huggingface_dataset.path='allenai/c4' \
--train_dataset.huggingface_dataset.name='en' \
--train_dataset.huggingface_dataset.streaming=True
```

---

## Running Experiments

Preview the resolved commands locally with the preset launcher. These commands
print the configuration without starting training.

```bash
python scripts/run_experiment.py adam
python scripts/run_experiment.py gn_adam --inner_loop_iter=60
python scripts/run_experiment.py pcg_jacobi
```

Other GN presets include `gn_muon`, `gn_sgd`, `gn_rmsprop` and
`pcg_interpolated`. See [the workflow](docs/tpu_workflow.md) for the launcher.
The GN presets enable single-batch solves and backtracking. Raw trainer defaults
are `gauss_newton=False`, `single_batch_inner=False`, `linesearch=False` and
`armijo_linesearch=False`. Raw commands that enable line search must pass
`--armijo_linesearch=True`. CG requires this even with a fixed scale or
`--linesearch=False` because it always evaluates candidates. Ordinary GN
without line search can omit the selector. For the default quadratic
diagnostics, use `--single_batch_inner=True`.

### Promises and Pitfalls of Second Order Optimization

[Paper recipes](experiments/paper.sh) supply the preset and overrides as Bash
arrays. From the repository root, preview one locally with either command.

```bash
source experiments/paper.sh
python3 scripts/run_experiment.py "${paper_g23[@]}"
bash scripts/tpu.sh 1 run "${paper_g23[@]}" --dry-run
```

| Experiment | Arrays |
|---|---|
| 45M AdamW and Adam-GN, including fidelity and transfer | `paper_a5`, `paper_g23` |
| 150M AdamW and Adam-GN | `paper_adam150`, `paper_gn150` |
| 45M K = 10, 30, 60, 120, 240 at B512 with matched decay | `paper_g41`, `paper_g42`, `paper_g16`, `paper_g43`, `paper_g44` |
| Same K order at B2048 | `paper_g46`, `paper_g47`, `paper_g15`, `paper_g48`, `paper_g49` |
| 150M damping, μ = 10⁻², 10⁻⁴, 10⁻⁶ | `paper_adamgn_1em2`, `paper_pcg_1em2` and their `1em4`, `1em6` variants |
| 150M cosine restarted per solve | `paper_restart_002`, `paper_restart_004` |
| 45M inner trajectories | `paper_inner_adam`, `paper_inner_rmsprop`, `paper_inner_sgd`, `paper_inner_msgd` |
| 45M ten-pass replay | `paper_replay_adam`, `paper_replay_gn` |
| Historical B720 commands | `paper_adam50`, `paper_muon` (8-device mesh), `paper_long_pcg` |

The recipes use the original warmup checkpoints and require bucket access for
training. W&B IDs in comments identify source runs. The launcher creates fresh
IDs. The inner Adam recipe uses g23 with K = 256 and inner logging enabled.
The solver commands alone cannot identify the exact appendix checkpoints.

For warmup-inclusive plots, 45M `total_tokens` already includes 50,331,648.
These 150M recipes preserve the historical zero origin, so add 150,011,904 once
for those plots. Use the raw 150M counter for efficiency from the checkpoint.

For the original B512 figure, use `paper_g18` at K = 60 (`optimizer_wd=0`).
`paper_g16` matches the other four runs at `0.001`. Before updating the figure,
verify that g16 has both `eval_loss` and `gn_quad/loss_improvement` at matching
`total_tokens` and use the same run in both panels.

### W&B history

GN and CG still report validation metrics under `eval_*` and device telemetry
under `tpu_*`. The outer training fields `accuracy`, `perplexity`, `gpu_memory`
and `linear_model_loss` are omitted. With `--log_inner_steps=True`, GN retains
`inner_loss` and `inner_quadratic_loss_improvement` on `inner_step` and omits
`inner_gpu_memory`. Ordinary GN keeps `learning_rate`.

For K sweeps, plot `gn_quad/inner_loss` against `total_tokens`. With
`--log_gn_quadratic=True`, GN and PCG report the undamped solve-batch
quadratic at the final proposal, before line-search scaling, on the same
rows as `gn_quad/loss_improvement`. This works with `--log_inner_steps=False`.
The optional `inner_loss` series still measures the iterate before each update.

| Former CG duplicate | Retained key |
|---|---|
| `learning_rate` | `adamw_learning_rate` |
| `cg_gn_jacobi_gvp_count` | `cg_gn_jacobi_probes` |
| `momentum_dir_norm` | `dir_norm` |

Use `--log_linesearch_trials=True` to include the historical
`ls_loss_improvement_*` fields on iterative GN runs. The default omits these
fields while retaining `step_size`, all `gn_quad/*` diagnostics and the
existing step and token axes. Rounded trial names can coincide at small
scales. Acceptance uses the numerical candidate losses.

### Replaying earlier experiments

The [pre-cleanup revision](https://github.com/gmbabreu/full-gauss-newton/tree/b64909e55c49aa2178be453b144aee02c6d6cb92)
contains the standalone `EasyLM.models.llama.llama_train_gn_layerwise` trainer,
normalized directions (`--normalize_step=True`) and the alternative grid
(`--armijo_linesearch=False` with `--ls_range`). Use that revision and the
original command for those experiments. Current code rejects normalized runs
and ambiguous search requests. It still accepts the old grid length as
inactive metadata on supported runs. Hyperparameter sweeps are unchanged.

Example SLURM templates are provided in `templates/` for multi-node or cluster execution.

---

# Example Experiments

## 150M AdamW Warmup Run

This warmup checkpoint is used as the initialization for subsequent AdamW and GN experiments.

Replace the placeholder values below with your own configuration:

- `<WANDB_PROJECT>`
- `<WANDB_ENTITY>`
- `<OUTPUT_DIR>`

```bash
export SLURM_ARRAY_JOB_ID=1
export SLURM_ARRAY_TASK_ID=1

python sweep_launcher.py \
    --program='EasyLM.models.llama.llama_train' \
    --mesh_dim='1,1,8' \
    --dtype='fp32' \
    --total_steps=4578 \
    --log_freq=100 \
    --eval_freq=500 \
    --eval_steps=50 \
    --save_model_freq=4578 \
    --save_milestone_freq=0 \
    --load_llama_config='' \
    --update_llama_config='' \
    --llama.base_model='150M' \
    --llama.initializer_range=1.0 \
    --load_dataset_state='' \
    --load_checkpoint='' \
    --optimizer.type='adamw' \
    --optimizer.accumulate_gradient_steps=1 \
    --optimizer.adamw_optimizer.lr_sched=constant_with_warmup \
    --optimizer.adamw_optimizer.lr=0.003 \
    --optimizer.adamw_optimizer.weight_decay=0 \
    --optimizer.adamw_optimizer.init_lr=0.0 \
    --optimizer.adamw_optimizer.end_lr=0.0 \
    --optimizer.adamw_optimizer.lr_warmup_steps=457 \
    --optimizer.adamw_optimizer.lr_decay_steps=4578 \
    --optimizer.adamw_optimizer.b1=0.9 \
    --optimizer.adamw_optimizer.b2=0.95 \
    --tokenizer='google-t5/t5-base' \
    --train_dataset.type='huggingface' \
    --train_dataset.text_processor.fields='text' \
    --train_dataset.text_processor.add_bos_token=False \
    --train_dataset.huggingface_dataset.path='allenai/c4' \
    --train_dataset.huggingface_dataset.name='en' \
    --train_dataset.huggingface_dataset.streaming=True \
    --train_dataset.huggingface_dataset.split='train' \
    --train_dataset_batch_size=32 \
    --eval_dataset.text_processor.fields='text' \
    --eval_dataset.text_processor.add_bos_token=False \
    --eval_dataset.huggingface_dataset.path='allenai/c4' \
    --eval_dataset.huggingface_dataset.name='en' \
    --eval_dataset.huggingface_dataset.split='validation' \
    --eval_dataset.huggingface_dataset.batch_size=32 \
    --checkpointer.save_optimizer_state=True \
    --wandb_project='<WANDB_PROJECT>' \
    --wandb_entity='<WANDB_ENTITY>' \
    --wandb_dir='/tmp' \
    --output_dir='<OUTPUT_DIR>/warmup_150m' \
    --notes='AdamW warmup 150M 5pct chinchilla'
```

---

## 150M Full Gauss–Newton Run

This example uses single-batch GN with backtracking. The historical grid recipe used a different set of candidate scales.

Before running:

1. Complete the warmup run above
2. Replace:
   - `<WANDB_PROJECT>`
   - `<WANDB_ENTITY>`
   - `<OUTPUT_DIR>`
   - `<WARMUP_CHECKPOINT_PATH>`

Example checkpoint path:

```text
trainstate_params::<OUTPUT_DIR>/warmup_150m/1_0/streaming_train_state
```

```bash
export SLURM_ARRAY_JOB_ID=2
export SLURM_ARRAY_TASK_ID=1

python sweep_launcher.py \
    --program='EasyLM.models.llama.llama_train_gn' \
    --mesh_dim='1,1,8' \
    --dtype='fp32' \
    --total_steps=500000 \
    --log_freq=1 \
    --eval_freq=1 \
    --eval_steps=50 \
    --inner_loop_iter=1831 \
    --save_model_freq=3 \
    --save_milestone_freq=0 \
    --load_checkpoint='<WARMUP_CHECKPOINT_PATH>' \
    --llama.base_model='150M' \
    --llama.initializer_range=1.0 \
    --load_dataset_state='' \
    --optimizer_type='muon' \
    --lr_sched='global_cosine' \
    --inner_loop_lr=0.003 \
    --global_warmup=0 \
    --inner_loop_warmup=0 \
    --optimizer_wd=0.001 \
    --inner_b1=0.9 \
    --inner_b2=0.999 \
    --inner_clip_gradient=1 \
    --weight_average=False \
    --linesearch=True \
    --single_batch_inner=True \
    --armijo_linesearch=True \
    --log_inner_steps=False \
    --tokenizer='google-t5/t5-base' \
    --train_dataset.type='huggingface' \
    --train_dataset.text_processor.fields='text' \
    --train_dataset.text_processor.add_bos_token=False \
    --train_dataset.huggingface_dataset.path='allenai/c4' \
    --train_dataset.huggingface_dataset.name='en' \
    --train_dataset.huggingface_dataset.streaming=True \
    --train_dataset.huggingface_dataset.split='train' \
    --train_dataset_batch_size=128 \
    --eval_dataset.text_processor.fields='text' \
    --eval_dataset.text_processor.add_bos_token=False \
    --eval_dataset.huggingface_dataset.path='allenai/c4' \
    --eval_dataset.huggingface_dataset.name='en' \
    --eval_dataset.huggingface_dataset.split='validation' \
    --eval_dataset.huggingface_dataset.batch_size=128 \
    --checkpointer.save_optimizer_state=True \
    --wandb_project='<WANDB_PROJECT>' \
    --wandb_entity='<WANDB_ENTITY>' \
    --wandb_dir='/tmp' \
    --output_dir='<OUTPUT_DIR>/gn_150m' \
    --notes='GN 150M with backtracking lr=0.003' \
    --gauss_newton=True \
    --reset_start=False
```

---

## Reproducing Paper Results

Experiments are conducted on:

- **45M- and 150M-parameter LLaMA models**
- **C4 dataset**
- AdamW, Muon, SOAP and full GN optimizers

For exact hyperparameters and setup details, see Appendix G of the paper.

---

## Logging and Checkpointing

The repository supports:

- Weights & Biases logging
- Local or remote checkpoint directories
- Automatic checkpoint resume
- Evaluation during training

Typical logging flags:

```bash
--wandb_project='<WANDB_PROJECT>' \
--wandb_entity='<WANDB_ENTITY>' \
--output_dir='<OUTPUT_DIR>'
```

---

## Known Issues

| Issue | Fix |
|---|---|
| `FlaxLogitsWarper` import error | Use `transformers==4.40.0` |
| Dataset streaming issues | Use `datasets==3.0.0` |
| `canonicalize_version` TypeError | Use `setuptools<68` |
| GN instability / negative loss | Reduce `inner_loop_lr` |
| Disk filling with `.msgpack` files | Periodically clear `/tmp/*.msgpack` |

---

## Acknowledgements

We gratefully acknowledge the creators of the [EasyLM](https://github.com/young-geng/EasyLM) project for developing the original framework on which this work builds.

---

## Citation

If you use this codebase or build upon our work, please cite:

```bibtex
@misc{abreu2025potentialsecondorderoptimizationllms,
      title={The Potential of Second-Order Optimization for LLMs: A Study with Full Gauss-Newton},
      author={Natalie Abreu and Nikhil Vyas and Sham Kakade and Depen Morwani},
      year={2025},
      eprint={2510.09378},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2510.09378},
}
```

---

## License

This project follows the same license as the original EasyLM repository (Apache 2.0). See `LICENSE` for details.
