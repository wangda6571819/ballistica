# DeepSeek 32B LoRA 微调指南

本项目提供了使用LoRA技术对DeepSeek 32B模型进行微调的完整解决方案。

## 🖥️ 硬件要求

### 推荐配置

#### 显卡 (GPU)
- **首选**: NVIDIA A100 40GB/80GB
- **次选**: NVIDIA RTX 4090 24GB (单卡或双卡)
- **备选**: NVIDIA RTX 3090 24GB (双卡配置)
- **最低**: NVIDIA RTX 3080 12GB (需要更多优化)

#### CPU
- **推荐**: Intel i9-13900K 或 AMD Ryzen 9 7950X3D
- **最低**: 16核心以上处理器

#### 内存 (RAM)
- **推荐**: 128GB DDR4/DDR5
- **最低**: 64GB DDR4/DDR5

#### 存储
- **系统盘**: 1TB NVMe SSD
- **数据盘**: 2TB NVMe SSD (用于模型和数据存储)

### 显存需求分析

| 配置 | 显存需求 | 批次大小 | 训练时间 |
|------|----------|----------|----------|
| 4bit量化 + LoRA | ~20GB | 1 | 较慢 |
| 4bit量化 + LoRA + 梯度检查点 | ~16GB | 1 | 慢 |
| 8bit量化 + LoRA | ~24GB | 1-2 | 中等 |
| FP16 + LoRA | ~40GB | 2-4 | 较快 |

## 📋 环境配置

### 1. 系统要求
- Ubuntu 20.04/22.04 或 CentOS 7/8
- CUDA 11.7+ 或 12.x
- Python 3.8-3.10

### 2. 快速开始

```bash
# 1. 克隆或下载项目文件
# 2. 配置环境
chmod +x setup_environment.sh
./setup_environment.sh

# 3. 激活虚拟环境
source venv/bin/activate

# 4. 准备训练数据
python data_preparation.py --output_file ./data/train.json

# 5. 开始训练
./run_training.sh
```

## 📁 项目结构

```
.
├── deepseek_lora_finetune.py    # 主训练脚本
├── data_preparation.py          # 数据预处理脚本
├── inference_test.py            # 推理测试脚本
├── setup_environment.sh         # 环境配置脚本
├── run_training.sh              # 训练启动脚本
├── train_config.yaml            # 训练配置文件
├── requirements.txt             # Python依赖
├── data/                        # 训练数据目录
│   └── train.json              # 训练数据文件
├── output/                      # 模型输出目录
└── logs/                       # 日志目录
```

## 🔧 配置说明

### LoRA 参数配置

```python
lora_config = LoraConfig(
    r=8,                    # 注意力维度 (4-64)
    lora_alpha=32,          # 缩放参数 (通常是r的2-4倍)
    lora_dropout=0.1,       # Dropout率
    target_modules=[        # 目标模块
        "q_proj", "v_proj", "k_proj", "o_proj",
        "gate_proj", "down_proj", "up_proj"
    ]
)
```

### 训练参数优化

#### 显存优化策略
1. **量化**: 使用4bit或8bit量化减少显存占用
2. **梯度累积**: 通过累积小批次模拟大批次
3. **梯度检查点**: 用计算时间换显存空间
4. **混合精度**: 使用BF16或FP16训练

#### 参数建议

| 显卡配置 | batch_size | gradient_accumulation | 量化 | 梯度检查点 |
|----------|------------|----------------------|------|------------|
| RTX 3080 12GB | 1 | 16 | 4bit | ✅ |
| RTX 3090 24GB | 1 | 8 | 4bit | ✅ |
| RTX 4090 24GB | 2 | 4 | 4bit | ❌ |
| A100 40GB | 4 | 2 | 8bit | ❌ |

## 📊 数据格式

训练数据应为JSON格式，每条数据包含：

```json
[
  {
    "instruction": "请解释什么是人工智能",
    "input": "",
    "output": "人工智能是计算机科学的一个分支..."
  },
  {
    "instruction": "根据给定信息总结要点",
    "input": "这里是需要总结的文本内容...",
    "output": "要点总结：1. ... 2. ... 3. ..."
  }
]
```

## 🚀 训练流程

### 1. 数据准备
```bash
# 使用示例数据
python data_preparation.py --output_file ./data/train.json

# 转换自定义数据
python data_preparation.py \
    --input_file your_data.json \
    --output_file ./data/train.json \
    --format alpaca
```

### 2. 启动训练
```bash
# 使用默认配置
./run_training.sh

# 自定义参数
python deepseek_lora_finetune.py \
    --model_name_or_path "deepseek-ai/deepseek-llm-32b-instruct" \
    --data_path "./data/train.json" \
    --output_dir "./output" \
    --num_train_epochs 3 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --learning_rate 5e-5 \
    --use_4bit true \
    --lora_r 8
```

### 3. 监控训练
训练过程中可以通过以下方式监控：
- 查看控制台输出的loss变化
- 检查`./logs`目录下的日志文件
- 使用TensorBoard或W&B (需要配置)

### 4. 模型测试
```bash
# 交互式测试
python inference_test.py \
    --base_model "deepseek-ai/deepseek-llm-32b-instruct" \
    --lora_path "./output" \
    --mode interactive

# 批量测试
python inference_test.py \
    --base_model "deepseek-ai/deepseek-llm-32b-instruct" \
    --lora_path "./output" \
    --mode batch
```

## ⚡ 性能优化

### 多卡训练
```bash
# 设置可用GPU
export CUDA_VISIBLE_DEVICES=0,1

# 使用DeepSpeed (需要额外配置)
deepspeed --num_gpus=2 deepseek_lora_finetune.py \
    --deepspeed ds_config.json \
    [其他参数...]
```

### 显存不足解决方案
1. 减小`per_device_train_batch_size`
2. 增加`gradient_accumulation_steps`
3. 启用`gradient_checkpointing`
4. 使用更激进的量化 (4bit)
5. 减小`max_length`
6. 减小LoRA的`r`值

## 🐛 常见问题

### Q: 显存不足怎么办？
A: 尝试以下方案：
- 使用4bit量化
- 减小批次大小
- 启用梯度检查点
- 减少序列长度

### Q: 训练速度太慢？
A: 可以：
- 增加批次大小
- 关闭梯度检查点
- 使用多卡训练
- 升级到更好的GPU

### Q: 模型效果不好？
A: 建议：
- 增加训练数据量
- 调整学习率
- 增加训练轮数
- 优化数据质量

## 📝 许可证

本项目遵循 Apache 2.0 许可证。

## 🤝 贡献

欢迎提交Issue和Pull Request来改进本项目！