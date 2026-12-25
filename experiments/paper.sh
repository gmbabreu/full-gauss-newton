# Source in Bash. Each paper_* array is a preset followed by launcher overrides.
# No commands run here. W&B IDs in comments identify the original runs only.

_paper_45=(
  --llama.base_model=45M --llama.max_position_embeddings=1024 --dtype=fp32 --seed=42
  --load_checkpoint=trainstate_params::gs://gfn-soo/checkpoints/script_runs/gn45_stage1/20261126T204955Z-92b6d6b7c1a8433a89f367b7e276e814/streaming_train_state
  --wandb_project=gfn-small-models --log_initial_eval=True
  --log_step_offset=0 --log_token_offset=50331648
)
_paper_stage1=(--output_dir=gs://gfn-soo/checkpoints/script_runs/gn45_stage1)
_paper_adam=(--train_dataset_batch_size=128 --optimizer.adamw_optimizer.lr=0.015
  --optimizer.adamw_optimizer.end_lr=0.0015 --optimizer.adamw_optimizer.weight_decay=0.01)
_paper_b256=(--train_dataset_batch_size=256 --n_micro=1 --log_freq=32 --eval_freq=32)
_paper_lr45=(--inner_loop_lr=0.0003 --end_lr=0.00003 --lr_sched=global_cosine)
_paper_gn45=(gn_adam "${_paper_45[@]}" "${_paper_stage1[@]}" "${_paper_lr45[@]}" --log_gn_quadratic=True)

# Token efficiency. Keep each run's full schedule even when the plot ends earlier.
paper_a5=(adam "${_paper_45[@]}" "${_paper_stage1[@]}" "${_paper_adam[@]}"
  --optimizer.adamw_optimizer.b2=0.99 --optimizer.adamw_optimizer.init_lr=0.0015
  --optimizer.adamw_optimizer.lr_decay_steps=11456 --total_steps=11456 --log_freq=192 --eval_freq=192)  # 4wukgy58
paper_g23=("${_paper_gn45[@]}" "${_paper_b256[@]}" --inner_loop_iter=60 --optimizer_wd=0.001
  --total_steps=3240 --schedule_steps=5728)  # yjs8okss, also fidelity and accepted-step transfer

# The archived 150M runs report from zero. Both -1/-1 and 0/0 give that origin.
_paper_150=(--llama.base_model=150M --dtype=fp32 --seed=42
  --load_checkpoint=trainstate_params::gs://gfn-soo/checkpoints/warmup_150m/1_0/streaming_train_state)
paper_adam150=(adam "${_paper_150[@]}" "${_paper_adam[@]}" --log_step_offset=-1 --log_token_offset=-1
  --optimizer.adamw_optimizer.b2=0.99 --optimizer.adamw_optimizer.init_lr=0.00015
  --optimizer.adamw_optimizer.lr_warmup_steps=57 --optimizer.adamw_optimizer.lr_decay_steps=21743
  --total_steps=21743 --log_freq=382 --eval_freq=382 --log_initial_eval=False)  # zska7a66
_paper_b2048=("${_paper_150[@]}" --train_dataset_batch_size=2048 --n_micro=4 --schedule_steps=1358)
_paper_long=(gn_adam "${_paper_b2048[@]}" --log_step_offset=0 --log_token_offset=0
  --total_steps=1358 --log_freq=24 --eval_freq=24 --log_gn_quadratic=False --end_lr=0 --optimizer_wd=0.001)
paper_gn150=("${_paper_long[@]}" --inner_loop_iter=60 --inner_loop_lr=0.002
  --lr_sched=global_cosine --log_initial_eval=False)  # 0d1uhdja
_paper_restart=("${_paper_long[@]}" --inner_loop_iter=50 --lr_sched=constant_with_inner_cosine
  --log_initial_eval=True --checkpointer.save_optimizer_state=False)
paper_restart_002=("${_paper_restart[@]}" --inner_loop_lr=0.002)  # 4af6smmg
paper_restart_004=("${_paper_restart[@]}" --inner_loop_lr=0.004)  # jdpnbwtv

# B512 K sweep. Use g16 for matched decay and g18 for the original figure.
_paper_b512=(--train_dataset_batch_size=512 --n_micro=1 --total_steps=1620
  --schedule_steps=2864 --log_freq=16 --eval_freq=16)
_paper_k512=("${_paper_gn45[@]}" "${_paper_b512[@]}")
paper_g41=("${_paper_k512[@]}" --inner_loop_iter=10  --optimizer_wd=0.001)  # kh8569vq
paper_g42=("${_paper_k512[@]}" --inner_loop_iter=30  --optimizer_wd=0.001)  # zvoqtzgc
paper_g16=("${_paper_k512[@]}" --inner_loop_iter=60  --optimizer_wd=0.001)  # cbuhv52a
paper_g18=("${_paper_k512[@]}" --inner_loop_iter=60  --optimizer_wd=0)      # su0jni5u
paper_g43=("${_paper_k512[@]}" --inner_loop_iter=120 --optimizer_wd=0.001)  # gd0vnt24
paper_g44=("${_paper_k512[@]}" --inner_loop_iter=240 --optimizer_wd=0.001)
_paper_k2048=("${_paper_gn45[@]}" --train_dataset_batch_size=2048 --n_micro=4 --total_steps=405
  --schedule_steps=716 --log_freq=4 --eval_freq=4 --optimizer_wd=0)
paper_g46=("${_paper_k2048[@]}" --inner_loop_iter=10)  # p2669ly6
paper_g47=("${_paper_k2048[@]}" --inner_loop_iter=30)
paper_g15=("${_paper_k2048[@]}" --inner_loop_iter=60)  # 9j5okkz6
paper_g48=("${_paper_k2048[@]}" --inner_loop_iter=120)
paper_g49=("${_paper_k2048[@]}" --inner_loop_iter=240)

# Damping. The 144-update prefix uses the full 1358-update horizon.
_paper_damping=("${_paper_b2048[@]}" --total_steps=144 --log_freq=1 --eval_freq=2
  --log_initial_eval=True --log_step_offset=-1 --log_token_offset=-1 --log_gn_quadratic=True
  --optimizer.adamw_optimizer.b1=0 --checkpointer.save_optimizer_state=False)
_paper_damped_adam=(gn_adam "${_paper_damping[@]}" --inner_loop_iter=60 --inner_loop_lr=0.002
  --lr_sched=global_cosine --end_lr=0 --optimizer_wd=0)
_paper_damped_cg=(pcg_jacobi "${_paper_damping[@]}" --lr_sched=global_cosine --cg_maxiter=128 --cg_tol=0.01)
paper_adamgn_1em2=("${_paper_damped_adam[@]}" --gn_damping_mu=1e-2)  # p0dd9g0z
paper_adamgn_1em4=("${_paper_damped_adam[@]}" --gn_damping_mu=1e-4)  # pqlgtizv
paper_adamgn_1em6=("${_paper_damped_adam[@]}" --gn_damping_mu=1e-6)  # rajn5u8x
paper_pcg_1em2=("${_paper_damped_cg[@]}" --cg_damping_mu=1e-2)  # n8et1xlb
paper_pcg_1em4=("${_paper_damped_cg[@]}" --cg_damping_mu=1e-4)  # kvq3sqaj
paper_pcg_1em6=("${_paper_damped_cg[@]}" --cg_damping_mu=1e-6)  # j8bt16pf

# Inner trajectories from the 45M solver commands.
_paper_inner=("${_paper_45[@]}" --inner_loop_iter=256 --log_inner_steps=True --log_gn_quadratic=True)
_paper_inner256=("${_paper_inner[@]}" "${_paper_stage1[@]}" "${_paper_b256[@]}"
  --total_steps=3240 --schedule_steps=5728 --optimizer_wd=0.001)
paper_inner_adam=(gn_adam "${_paper_inner256[@]}" "${_paper_lr45[@]}")
paper_inner_rmsprop=(gn_rmsprop "${_paper_inner256[@]}" --inner_b1=0 --inner_b2=0.999
  --lr_sched=global_cosine --inner_loop_lr=0.00025 --end_lr=0.000025)
_paper_sgd=(gn_sgd "${_paper_inner[@]}" "${_paper_b512[@]}" --lr_sched=global_cosine)
paper_inner_sgd=("${_paper_sgd[@]}" --inner_sgd_momentum=0 --inner_loop_lr=0.04 --end_lr=0.004)
paper_inner_msgd=("${_paper_sgd[@]}" --inner_sgd_momentum=0.99 --inner_loop_lr=0.020712875 --end_lr=0.0020712875)

# Archived B720 solver commands. No verified link to the exact appendix checkpoints.
_paper_b720=(--train_dataset_batch_size=720 --total_steps=3000 --seed=42 --output_dir=/tmp
  --checkpointer.save_optimizer_state=False --log_step_offset=0 --log_token_offset=0)
paper_adam50=(gn_adam "${_paper_b720[@]}" --dtype=bf16 --inner_loop_iter=50
  --inner_loop_lr=0.001 --log_inner_steps=True --log_gn_quadratic=True)
paper_muon=(gn_muon "${_paper_b720[@]}" --mesh_dim=8,1,1 --dtype=fp32 --n_micro=4
  --inner_loop_iter=50 --inner_loop_lr=0.003 --condition_log=True --condition_every=50)
paper_long_pcg=(pcg_jacobi "${_paper_b720[@]}" --dtype=bf16 --n_micro=4
  --lr_sched=global_cosine --inner_loop_lr=0.003 --inner_b1=0 --inner_clip_gradient=1 --optimizer_wd=0.001
  --cg_damping_mu=1e-5 --cg_maxiter=10000 --cg_tol=0.05 --log_gn_quadratic=True)

# Ten passes. Translate the old adam200/gn200 batch counts (7fb28cc) to packed tokens.
_paper_replay=(--train_dataset.huggingface_dataset.repeat_first_n_tokens=149684224)
paper_replay_adam=(adam "${_paper_45[@]}" "${_paper_stage1[@]}" "${_paper_adam[@]}" "${_paper_replay[@]}"
  --optimizer.adamw_optimizer.b2=0.95 --optimizer.adamw_optimizer.init_lr=0.0015
  --optimizer.adamw_optimizer.lr_decay_steps=11420 --total_steps=11420 --log_freq=64 --eval_freq=64)
paper_replay_gn=("${_paper_gn45[@]}" "${_paper_b256[@]}" "${_paper_replay[@]}"
  --inner_loop_iter=60 --optimizer_wd=0.001 --total_steps=5710 --schedule_steps=5710)
