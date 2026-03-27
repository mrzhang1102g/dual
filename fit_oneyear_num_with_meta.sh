#!/bin/bash
set -e

# ============================================================
# DualSG — FIT纯数值流(带元数据)训练脚本
# ------------------------------------------------------------
# 模型: DualSG_Fit_Numerical_Meta
# 数据: FIT_Meta(返回city/gender/age/element四个id)
# ============================================================

# 1)任务与模型配置
TASK_ARGS="
  --task_name long_term_forecast_meta
  --is_training 1
  --model DualSG_Fit_Numerical_Meta
  --model_id FIT_Num_Meta_48_24
  --data FIT_Meta
  --inverse
"

# 2)数据集配置(按你的真实路径改)
DATA_ARGS="
  --root_path ./dataset/FIT_DualSG/
  --data_path fit_dualsg_all.json
  --features S
  --target trend
"

# 3)时间序列长度配置
# 常用设置:输入2年=48步；预测1年=24步
# 如果你要预测半年，把pred_len改成12
SEQ_ARGS="
  --seq_len 48
  --label_len 0
  --pred_len 24
  --patch_len 16
  --stride 8
"

# 4)模型结构参数(数值流主干)
MODEL_ARGS="
  --enc_in 1
  --dec_in 1
  --c_out 1
  --e_layers 2
  --d_layers 1
  --n_heads 4
  --d_model 64
  --d_ff 256
  --dropout 0.1
  --patch_adaptive 1
"

# 5)训练超参数
TRAIN_ARGS="
  --batch_size 200
  --train_epochs 10
  --patience 20
  --loss MAE
  --learning_rate 0.001
  --seed 2026
"

# 6)GPU配置
GPU_ARGS="--gpu 0"

# 7)启动训练
python -u run.py \
  $TASK_ARGS \
  $DATA_ARGS \
  $SEQ_ARGS \
  $MODEL_ARGS \
  $TRAIN_ARGS \
  $GPU_ARGS
