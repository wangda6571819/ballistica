#!/bin/bash

# DeepSeek 32B LoRA 微调启动脚本

set -e

echo "=== DeepSeek 32B LoRA 微调 ==="

# 检查GPU
echo "检查GPU状态..."
nvidia-smi

# 创建必要目录
mkdir -p ./data
mkdir -p ./output
mkdir -p ./logs

# 准备示例数据（如果不存在）
if [ ! -f "./data/train.json" ]; then
    echo "准备训练数据..."
    python data_preparation.py --output_file ./data/train.json
fi

# 设置环境变量
export CUDA_VISIBLE_DEVICES=0,1  # 根据可用GPU数量调整
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8

# 启动训练
echo "开始训练..."
python deepseek_lora_finetune.py \
    --model_name_or_path "deepseek-ai/deepseek-llm-32b-instruct" \
    --data_path "./data/train.json" \
    --output_dir "./output" \
    --overwrite_output_dir true \
    --num_train_epochs 3 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --learning_rate 5e-5 \
    --weight_decay 0.01 \
    --lr_scheduler_type "cosine" \
    --warmup_ratio 0.1 \
    --logging_steps 10 \
    --save_steps 500 \
    --save_total_limit 2 \
    --bf16 true \
    --gradient_checkpointing true \
    --dataloader_pin_memory false \
    --remove_unused_columns false \
    --optim "adamw_bnb_8bit" \
    --seed 42 \
    --use_4bit true \
    --lora_r 8 \
    --lora_alpha 32 \
    --lora_dropout 0.1 \
    --lora_target_modules "q_proj,v_proj,k_proj,o_proj,gate_proj,down_proj,up_proj" \
    --max_length 2048 \
    --report_to "none"

echo "训练完成！"
echo "模型保存在: ./output"