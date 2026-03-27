#!/bin/bash

# ============================================================
# DualSG-Fusion — GeoStyle（52 → 26 预测）
# Main Experiment: Residual Fusion (Full)
# ============================================================


# ============================================================
# 1. 任务与模型配置
# ============================================================
TASK_ARGS="
  --task_name geo_fusion_forecast
  --is_training 1
  --model DualSG_Geo_Fusion
  --model_id Geo_Fusion_52_26_residual_main
  --data Geo_Fusion
"


# ============================================================
# 2. 数据集配置
# ============================================================
DATA_ARGS="
  --root_path ./dataset/Geo_DualSG/
  --data_path geo_dualsg_all.json
  --features S
  --caption_emb_path ./dataset/Geo_DualSG/geo_caption_emb_all.pt
"


# ============================================================
# 3. 时间序列长度配置
# ============================================================
SEQ_ARGS="
  --seq_len 52
  --label_len 0
  --pred_len 26
  --patch_len 4
  --stride 2
"


# ============================================================
# 4. 模型结构参数（数值流主干，保持不变）
# ============================================================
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


# ============================================================
# 5. 训练超参数（主实验固定）
# ============================================================
TRAIN_ARGS="
  --batch_size 512
  --train_epochs 100
  --loss MAE
  --learning_rate 0.001
  --lr_num 0.001
  --lr_text 0.001
  --patience 20
"


# ============================================================
# 6. 融合参数（Residual 文本纠偏｜主方法）
# ============================================================
FUSION_ARGS="
  --text_mode residual
  --use_vol_prior 1
  --beta_delta 0.001
  --num_model_path ./checkpoints/GeoStyle_Num_52_26_20251230_170602/checkpoint.pth
"


# ============================================================
# 7. GPU 配置
# ============================================================
GPU_ARGS="
  --gpu 4
"


# ============================================================
# 8. 启动训练
# ============================================================
python -u run.py \
  $TASK_ARGS \
  $DATA_ARGS \
  $SEQ_ARGS \
  $MODEL_ARGS \
  $TRAIN_ARGS \
  $FUSION_ARGS \
  $GPU_ARGS
