#!/bin/bash

# ============================================================
# DualSG-Num — FIT（48 → 24 预测）
# 从0开始训练：不加载num_model_path
# ============================================================

TASK_ARGS="
  --task_name fusion_forecast
  --is_training 1
  --model DualSG_Fit_Fusion
  --model_id FIT_Fusion_48_24_Pure_Num
  --data FIT_Fusion
  --inverse
"

DATA_ARGS="
  --root_path ./dataset/FIT_DualSG/
  --data_path fit_dualsg_all_new.json
  --features S
"

SEQ_ARGS="
  --seq_len 48
  --label_len 0
  --pred_len 24
"

MODEL_ARGS="
  --enc_in 1
  --dec_in 1
  --c_out 1
  --e_layers 2
  --d_layers 1
  --n_heads 4
  --d_model 64
  --d_ff 256
  --patch_adaptive 1
"

TRAIN_ARGS="
  --batch_size 800
  --train_epochs 100
  --loss MAE
  --learning_rate 0.001
  --lr_num 0.001
  --lr_text 0.001
  --patience 20
"

FUSION_ARGS="
  --disable_text
  --text_mode residual
  --use_vol_prior 1
  --alpha 1.0
  --delta_scale 1.0
  --force_gain -1
  --caption_emb_path ./dataset/FIT_DualSG/fit_caption_emb_all_new.pt
"

GPU_ARGS="
  --gpu 0
"

python -u run.py \
  $TASK_ARGS \
  $DATA_ARGS \
  $SEQ_ARGS \
  $MODEL_ARGS \
  $TRAIN_ARGS \
  $FUSION_ARGS \
  $GPU_ARGS
