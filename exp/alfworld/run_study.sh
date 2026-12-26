#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
arm=${1:-R}
seed=${SEED:-11}
export ALFWORLD_DATA=${ALFWORLD_DATA:-"$PWD/../alfdata"}
export RAY_USAGE_STATS_ENABLED=0 VLLM_USE_V1=1 HYDRA_FULL_ERROR=1
out=${OUT:-"checkpoints/study/$arm-$seed"}
mkdir -p "$out"
{
prediction='' gain='' sp=0 id=0
case "$arm" in
 R) ;;
 EnvRL) sp=0.2; id=0.2 ;;
 EnvRL-SP) sp=0.2 ;;
 T) prediction=text ;;
 V) prediction=vector ;;
 V-raw) prediction=raw ;;
 V-mean) prediction=mean ;;
 P) gain=gain ;;
 VP) prediction=vector; gain=gain ;;
 VP-perm|VP-self|V-shadow) prediction=vector; gain=${arm#*-} ;;
 *) echo "Unsupported arm $arm"; exit 2 ;;
esac
gpus=${NUM_GPUS:-1}
micro=${MICRO:-1}
steps=${STEPS:-1}
if [[ $steps == 1 && $sp != 0 ]]; then export DECAY=none; fi
model=${MODEL_PATH:-Qwen/Qwen2.5-1.5B-Instruct}
echo "arm=$arm seed=$seed gpus=$gpus model=$model steps=$steps"
python -m examples.data_preprocess.prepare --mode text --train_data_size 16 --val_data_size "${VAL_SIZE:-128}" --local_dir data/alfworld
if [[ ${CONFIG_ONLY:-0} == 0 ]]; then
 python -c 'import sys,torch; print(torch.__version__,torch.cuda.device_count()); sys.exit("Requires CUDA and requested GPU count") if torch.cuda.device_count()<int(sys.argv[1]) else None' "$gpus"
 test -d "$ALFWORLD_DATA/json_2.1.1/train"
 entry=(python -m exp.main)
else
 entry=(python -m exp.latent.config)
fi
extras=("+data.seed=$seed")
if [[ -n $prediction ]]; then extras+=("+actor_rollout_ref.actor.prediction=$prediction"); fi
if [[ -n $gain ]]; then extras+=("+actor_rollout_ref.actor.gain_mode=$gain" '+env.complete_predicates=[opened,holds,inreceptacle]'); fi
"${entry[@]}" algorithm.adv_estimator=grpo +actor_rollout_ref.rollout.seed="$seed" data.train_files=data/alfworld/text/train.parquet data.val_files=data/alfworld/text/test.parquet \
 data.train_batch_size=16 data.val_batch_size="${VAL_SIZE:-128}" data.max_prompt_length=2048 data.max_response_length=512 \
 data.filter_overlong_prompts=True data.return_raw_chat=True actor_rollout_ref.model.path="$model" \
 actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.model.use_remove_padding=True \
 actor_rollout_ref.actor.ppo_mini_batch_size=$((gpus*micro)) actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="$micro" \
 actor_rollout_ref.actor.use_kl_loss=True actor_rollout_ref.actor.kl_loss_coef=0.01 actor_rollout_ref.actor.kl_loss_type=low_var_kl \
 actor_rollout_ref.model.enable_gradient_checkpointing=True actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="$micro" \
 actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.gpu_memory_utilization=0.7 \
 actor_rollout_ref.rollout.enable_chunked_prefill=False actor_rollout_ref.rollout.enforce_eager=False actor_rollout_ref.rollout.free_cache_engine=False \
 +actor_rollout_ref.rollout.engine_kwargs.vllm.block_size=256 actor_rollout_ref.rollout.val_kwargs.temperature=0 actor_rollout_ref.rollout.val_kwargs.do_sample=False \
 actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="$micro" actor_rollout_ref.ref.fsdp_config.param_offload=True \
 actor_rollout_ref.actor.use_invalid_action_penalty=True actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 algorithm.use_kl_in_reward=False \
 +env.study_split=True env.env_name=alfworld/AlfredTWEnv env.seed="$seed" env.max_steps="${HORIZON:-50}" env.rollout.n=8 env.resources_per_worker.num_cpus=0.1 env.history_length=2 \
 'trainer.logger=[console]' trainer.project_name=alfworld_grpo trainer.experiment_name="$arm-$seed" trainer.n_gpus_per_node="$gpus" trainer.nnodes=1 \
 trainer.save_freq="${SAVE_FREQ:-1}" trainer.test_freq="${TEST_FREQ:--1}" trainer.total_epochs="$steps" trainer.total_training_steps="$steps" \
 trainer.validation_data_dir="$out" trainer.default_local_dir="$out" trainer.val_before_train="${VALIDATE_FIRST:-False}" trainer.resume_mode="${RESUME:-disable}" \
 +actor_rollout_ref.actor.sp_coef="$sp" +actor_rollout_ref.actor.id_coef="$id" +actor_rollout_ref.actor.sp_coef_min=0.0 +actor_rollout_ref.actor.id_coef_min=0.0 \
 +actor_rollout_ref.actor.coef_decay="${DECAY:-cos}" +actor_rollout_ref.actor.aux_data_ratio=1.0 +actor_rollout_ref.actor.aux_max_length=2560 \
 +actor_rollout_ref.actor.aux_history_length=2 +actor_rollout_ref.actor.aux_micro_batch_size=8 \
 +actor_rollout_ref.actor.interaction_budget="${BUDGET:-100000}" +actor_rollout_ref.actor.prediction_weight="${WEIGHT:-0.1}" "${extras[@]}"
} 2>&1 | tee -a "$out/train.log"
