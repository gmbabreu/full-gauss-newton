# Solve-token reporting

For warmup-inclusive plots, use `total_tokens`. It counts the warmup offset and
continuation solve tokens, including repeated passes. `dataset_total_tokens`
also counts auxiliary data such as GN line-search batches.

AdamW and GN presets apply `--log_token_offset=150011904` automatically when
starting from the shared 150M warmup checkpoint. For the 45M warmup, pass
`--log_token_offset=50331648`. Direct trainer commands need the offset explicitly
for either model. The offset changes reporting only.

For plots measured from the checkpoint, subtract the warmup from a
warmup-inclusive counter. Apply the offset only once when plotting older runs
whose counters start at zero.
