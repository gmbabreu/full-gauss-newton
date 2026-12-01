# Warmup-inclusive token plots

The comparison axis is shared warmup token positions plus continuation solve
token positions. For 150M the warmup budget is 4,578 updates × 32 sequences ×
1,024 positions = 150,011,904. This uses the completed warmup's configured budget.
For 45M the warmup is 384 × 128 × 1,024 = 50,331,648.

## Historical W&B exports

The operator's project backfill reported 273 updated runs, one skipped warmup
run (6gwdymdb), and three runs requiring review. The backfill stored
analysis_solve_token_offset in each eligible run's config. Downloaded history
retains the recorded token coordinates.

Apply the correction once while reading raw history.

~~~python
correction = int(run.config.get("analysis_solve_token_offset", 0))
plot_tokens = raw_solve_tokens + correction
~~~

For the selected 150M paper runs, raw_solve_tokens is the history total_tokens
column. For older runs that only logged steps, reconstruct the solve-token
coordinate using the run's actual batch/inner-loop accounting before adding the
correction. A missing correction on an unverified legacy run requires review.

The exported 45M runs already include 50,331,648 in total_tokens and
cumulative_tokens. Plot those recorded counters directly.

Use the solve-token counter for these comparisons. dataset_total_tokens also
tracks auxiliary data consumption, including line-search batches.

## Future preset runs

scripts/presets/_common.json explicitly sets log_step_offset=0 and
log_token_offset=150011904 for the shared 150M warmup checkpoint.
scripts/run_experiment.py retains these defaults for direct 150M branches from
that checkpoint across projects. It drops inherited offsets for other model
sizes, checkpoints, dataset-state loads and CG recovery, while preserving
explicit CLI and per-preset offsets. Both AdamW and GN presets use this path.

These future runs log warmup-inclusive total_tokens and cumulative_tokens.
Their additional analysis correction is zero. Full-state recovery inherits its
saved reporting state. Direct trainer invocations must pass the reporting
offsets themselves.

## Figures and W&B panels

The delivered paper_figures_warmup_inclusive bundle already adds 150,011,904 to
the selected historical 150M trajectories in render.py. Use its original data/
histories.csv input. Feeding pretranslated histories to that renderer would add
the offset twice.

For a historical zero-origin 150M W&B panel, use the X-axis expression
total_tokens + 150011904. A panel containing future warmup-inclusive counters
needs the recorded coordinate directly. The config backfill alone does not
change existing panels.

Adding warmup translates a linear axis and can change apparent curvature on a
logarithmic axis. Apply the same origin convention to both model sizes before
interpreting their curve shapes.
