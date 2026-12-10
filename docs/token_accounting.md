# Solve-token reporting

For warmup-inclusive plots, use `total_tokens`. It counts the warmup offset and
continuation solve tokens, including repeated passes. `dataset_total_tokens`
also counts auxiliary data such as GN line-search batches.

AdamW and GN presets apply both reporting offsets automatically when starting
from the shared 150M warmup checkpoint. For parameter-only 45M starts, pass
`--log_step_offset=0 --log_token_offset=50331648`. For direct 150M starts from
the shared warmup checkpoint, pass `--log_step_offset=0 --log_token_offset=150011904`.
These offsets affect reporting only.

For plots measured from the checkpoint, subtract the warmup from a
warmup-inclusive counter. Apply the offset only once when plotting older runs
whose counters start at zero.
