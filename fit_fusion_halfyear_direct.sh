#!/bin/bash

# ============================================================
# DualSG-Fusion — FIT（48 → 12 预测）
# Half-year Direct 
# ============================================================


# ============================================================
# 1. 任务与模型配置
# ============================================================
TASK_ARGS="
  --task_name fusion_forecast
  --is_training 1
  --model DualSG_Fit_Fusion
  --model_id FIT_Fusion_48_12_direct_main
  --data FIT_Fusion
  --inverse
"


# ============================================================
# 2. 数据集配置
# ============================================================
DATA_ARGS="
  --root_path ./dataset/FIT_DualSG/
  --data_path fit_dualsg_all.json
  --features S
"


# ============================================================
# 3. 时间序列长度配置
# ============================================================
SEQ_ARGS="
  --seq_len 48
  --label_len 0
  --pred_len 12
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
# 5. 训练超参数（与主实验一致）
# ============================================================
TRAIN_ARGS="
  --batch_size 800
  --train_epochs 100
  --loss MAE
  --learning_rate 0.001
  --lr_num 0.001
  --lr_text 0.001
  --patience 20
"


# ============================================================
# 6. 融合参数（Direct 文本预测）
# ============================================================
FUSION_ARGS="
  --text_mode direct
  --caption_emb_path ./dataset/FIT_DualSG/fit_caption_emb_all.pt
  --num_model_path ./checkpoints/long_term_forecast_meta_FIT_Meta_48_12_DualSG_Numerical_Meta_GPT2_FIT_Meta_CD0_use_fullmodel0_1/checkpoint.pth
"


# ============================================================
# 7. GPU 配置
# ============================================================
GPU_ARGS="
  --gpu 0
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
