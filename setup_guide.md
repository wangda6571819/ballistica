# DeepSeek-32B LORA微调安装和使用指南

## 1. 环境准备

### 1.1 系统要求
- **操作系统**: Ubuntu 20.04/22.04, CentOS 8+, 或 Windows 11 + WSL2
- **Python**: 3.9-3.11
- **CUDA**: 12.1+ (推荐)
- **显卡驱动**: 535.xx+

### 1.2 创建虚拟环境

```bash
# 使用conda创建环境
conda create -n deepseek python=3.10
conda activate deepseek

# 或使用venv
python -m venv deepseek_env
source deepseek_env/bin/activate  # Linux/Mac
# deepseek_env\Scripts\activate  # Windows
```

### 1.3 安装CUDA和PyTorch

```bash
# 安装PyTorch (CUDA 12.1版本)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 验证CUDA是否可用
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}, GPU count: {torch.cuda.device_count()}')"
```

## 2. 安装依赖

```bash
# 安装所有依赖
pip install -r requirements.txt

# 如果安装flash-attention失败，可以跳过
pip install -r requirements.txt --ignore-requires-python

# 手动安装flash-attention（可选，但推荐）
pip install flash-attn --no-build-isolation
```

## 3. 数据准备

### 3.1 数据格式

训练数据应为JSON格式，每个样本包含以下字段：

```json
[
  {
    "instruction": "请解释什么是机器学习",
    "input": "",
    "output": "机器学习是人工智能的一个分支，它让计算机能够从数据中学习..."
  },
  {
    "instruction": "翻译以下句子",
    "input": "Hello, how are you?",
    "output": "你好，你好吗？"
  }
]
```

### 3.2 创建示例数据

```bash
mkdir -p data
```

创建 `data/train.json`:
```json
[
  {
    "instruction": "请介绍一下人工智能的发展历史",
    "input": "",
    "output": "人工智能的发展可以追溯到20世纪40年代。1950年，阿兰·图灵提出了著名的图灵测试..."
  },
  {
    "instruction": "解释深度学习和机器学习的区别",
    "input": "",
    "output": "机器学习是人工智能的一个子集，而深度学习又是机器学习的一个子集..."
  }
]
```

## 4. 开始训练

### 4.1 使用简化版脚本（推荐新手）

```bash
# 直接运行，脚本会自动创建示例数据
python simple_lora_train.py
```

### 4.2 使用完整版脚本

```bash
python deepseek32b_lora_training.py \
    --model_name_or_path deepseek-ai/deepseek-r1-distill-qwen-32b \
    --data_path ./data/train.json \
    --output_dir ./output/deepseek32b_lora \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 32 \
    --num_train_epochs 3 \
    --learning_rate 5e-5 \
    --lr_scheduler_type cosine \
    --warmup_steps 100 \
    --logging_steps 10 \
    --save_steps 500 \
    --bf16 True \
    --gradient_checkpointing True \
    --lora_r 16 \
    --lora_alpha 32 \
    --lora_dropout 0.05 \
    --use_4bit True
```

### 4.3 训练参数说明

- `per_device_train_batch_size`: 每个GPU的批次大小，显存不足时减小
- `gradient_accumulation_steps`: 梯度累积步数，用于模拟大批次
- `learning_rate`: 学习率，LORA推荐5e-5
- `lora_r`: LORA秩，影响模型容量
- `lora_alpha`: LORA缩放因子，通常为2*r
- `use_4bit`: 使用4bit量化，显著减少显存占用

## 5. 监控训练

### 5.1 查看训练日志

```bash
# 查看实时日志
tail -f output/deepseek32b_lora/trainer_state.json

# 使用tensorboard（如果安装了）
tensorboard --logdir output/deepseek32b_lora/logs
```

### 5.2 GPU监控

```bash
# 实时监控GPU使用情况
watch -n 1 nvidia-smi

# 或使用gpustat（需要安装）
pip install gpustat
gpustat -i 1
```

## 6. 模型推理

### 6.1 交互式对话

```bash
python inference.py \
    --base_model deepseek-ai/deepseek-r1-distill-qwen-32b \
    --lora_model ./output/deepseek32b_lora \
    --mode chat
```

### 6.2 单次推理

```bash
python inference.py \
    --base_model deepseek-ai/deepseek-r1-distill-qwen-32b \
    --lora_model ./output/deepseek32b_lora \
    --mode single \
    --prompt "请解释量子计算的基本原理"
```

### 6.3 批量推理

```bash
# 创建问题文件
echo '["什么是深度学习？", "AI的未来发展趋势是什么？"]' > questions.json

# 批量推理
python inference.py \
    --base_model deepseek-ai/deepseek-r1-distill-qwen-32b \
    --lora_model ./output/deepseek32b_lora \
    --mode batch \
    --input_file questions.json \
    --output_file results.json
```

## 7. 常见问题和解决方案

### 7.1 显存不足

**问题**: CUDA out of memory

**解决方案**:
1. 减小 `per_device_train_batch_size` 到 1
2. 增加 `gradient_accumulation_steps`
3. 启用 `gradient_checkpointing`
4. 使用更激进的量化（4bit）
5. 减小 `max_seq_length`

```bash
# 极限显存优化配置
python simple_lora_train.py \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 64 \
    --gradient_checkpointing True \
    --max_length 1024
```

### 7.2 训练速度慢

**解决方案**:
1. 使用更大的 `per_device_train_batch_size`
2. 启用 `bf16` 混合精度训练
3. 安装 `flash-attention`
4. 使用更快的存储（NVMe SSD）

### 7.3 模型下载失败

**解决方案**:
```bash
# 设置HuggingFace镜像
export HF_ENDPOINT=https://hf-mirror.com

# 或使用代理
export HF_HUB_ENABLE_HF_TRANSFER=1
```

### 7.4 依赖安装失败

**解决方案**:
```bash
# 更新pip
pip install --upgrade pip

# 使用清华源
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 分步安装关键依赖
pip install torch transformers
pip install peft bitsandbytes
pip install datasets accelerate
```

## 8. 性能优化建议

### 8.1 硬件优化
- 确保GPU温度在80°C以下
- 使用高速NVMe SSD存储数据
- 确保内存充足，避免swap

### 8.2 软件优化
- 使用最新版本的PyTorch和Transformers
- 启用编译优化：`torch.compile()`
- 使用适当的数据加载器工作进程数

### 8.3 训练优化
- 合理设置学习率调度器
- 使用梯度裁剪防止梯度爆炸
- 定期保存检查点

## 9. 进阶使用

### 9.1 多GPU训练

```bash
# 使用torchrun进行多GPU训练
torchrun --nproc_per_node=2 deepseek32b_lora_training.py \
    --model_name_or_path deepseek-ai/deepseek-r1-distill-qwen-32b \
    --data_path ./data/train.json \
    --output_dir ./output/deepseek32b_lora_multi \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 16
```

### 9.2 使用DeepSpeed

```bash
# 安装DeepSpeed
pip install deepspeed

# 创建DeepSpeed配置文件 ds_config.json
cat > ds_config.json << EOF
{
    "train_batch_size": 32,
    "train_micro_batch_size_per_gpu": 1,
    "gradient_accumulation_steps": 32,
    "optimizer": {
        "type": "AdamW",
        "params": {
            "lr": 5e-5,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "weight_decay": 0.01
        }
    },
    "fp16": {
        "enabled": false
    },
    "bf16": {
        "enabled": true
    },
    "zero_optimization": {
        "stage": 2,
        "offload_optimizer": {
            "device": "cpu"
        },
        "allgather_partitions": true,
        "allgather_bucket_size": 2e8,
        "overlap_comm": true,
        "reduce_scatter": true,
        "reduce_bucket_size": 2e8,
        "contiguous_gradients": true
    }
}
EOF

# 使用DeepSpeed训练
deepspeed deepseek32b_lora_training.py --deepspeed ds_config.json
```

## 10. 模型评估

### 10.1 计算困惑度

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

def calculate_perplexity(model, tokenizer, text):
    inputs = tokenizer.encode(text, return_tensors='pt')
    with torch.no_grad():
        outputs = model(inputs, labels=inputs)
        loss = outputs.loss
        perplexity = torch.exp(loss)
    return perplexity.item()
```

### 10.2 生成质量评估

使用BLEU、ROUGE等指标评估生成质量，或进行人工评估。

## 11. 部署和服务化

### 11.1 本地API服务

```python
from flask import Flask, request, jsonify
from inference import DeepSeekInference

app = Flask(__name__)
inference = DeepSeekInference("path/to/base/model", "path/to/lora/model")

@app.route('/generate', methods=['POST'])
def generate():
    data = request.json
    prompt = data.get('prompt', '')
    response = inference.generate(inference.format_prompt(prompt))
    return jsonify({'response': response})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
```

### 11.2 使用vLLM加速推理

```bash
pip install vllm

# 启动vLLM服务
python -m vllm.entrypoints.api_server \
    --model path/to/merged/model \
    --host 0.0.0.0 \
    --port 8000
```

这个指南涵盖了从环境搭建到模型部署的完整流程。根据您的具体需求和硬件配置，可以调整相应的参数和配置。