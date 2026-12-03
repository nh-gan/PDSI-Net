#!/bin/bash
# Official APN (decisionintelligence/APN, AAAI 2026) with the hyperparameters of its official script.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_ROOT}" || exit 1
GPU_ID=${1:-0}
use_multi_gpu=0
if [ $use_multi_gpu -eq 0 ]; then
    launch_command="python"
else
    launch_command="accelerate launch"
fi

model_name="APN"

dataset_root_path=storage/datasets/MIMIC_III_DeBrouwer2019
dataset_name=$(basename "$0" .sh) # file name

seq_len=72
pred_len=3
n_vars=96
d_model=16
learning_rate=0.02
batch_size=32
dropout=0
npatch=50
te_dim=16

model_id="${model_name}_${dataset_name}_sl${seq_len}_pl${pred_len}_dm${d_model}_lr${learning_rate}_bs${batch_size}_dp${dropout}_p${npatch}_tedim${te_dim}"

$launch_command main.py \
    --gpu_id $GPU_ID \
    --is_training 1 \
    --loss "MSE" \
    --use_multi_gpu $use_multi_gpu \
    --dataset_root_path $dataset_root_path \
    --model_id $model_id \
    --model_name $model_name \
    --dataset_name $dataset_name \
    --features M \
    --seq_len $seq_len \
    --pred_len $pred_len \
    --enc_in $n_vars \
    --dec_in $n_vars \
    --c_out $n_vars \
    --train_epochs 200 \
    --patience 10 \
    --val_interval 1 \
    --itr 5 \
    --batch_size $batch_size \
    --learning_rate $learning_rate \
    --d_model $d_model \
    --dropout $dropout \
    --apn_npatch $npatch \
    --apn_te_dim $te_dim
