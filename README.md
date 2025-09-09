# DeepSeek-32B LORA微调完整解决方案

这是一个完整的DeepSeek-32B模型LORA微调解决方案，包含硬件配置建议、训练代码、推理脚本和详细的使用指南。

## 📁 文件结构

```
├── README.md                      # 本文件，项目概览
├── deepseek32b_lora_setup.md      # 详细硬件配置指南
├── setup_guide.md                 # 完整安装和使用指南
├── requirements.txt               # Python依赖包列表
├── quick_start.sh                 # 快速安装脚本
├── deepseek32b_lora_training.py   # 完整版训练脚本
├── simple_lora_train.py           # 简化版训练脚本（推荐新手）
├── inference.py                   # 模型推理脚本
└── data/                          # 训练数据目录
    └── train.json                 # 示例训练数据
```

## 🚀 快速开始

### 1. 一键安装环境

```bash
# 克隆或下载所有文件到本地
# 运行快速安装脚本
./quick_start.sh
```

### 2. 开始训练

```bash
# 使用简化版脚本（推荐）
python simple_lora_train.py

# 或使用完整版脚本
python deepseek32b_lora_training.py \
    --model_name_or_path deepseek-ai/deepseek-r1-distill-qwen-32b \
    --data_path ./data/train.json \
    --output_dir ./output/deepseek32b_lora \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 32 \
    --num_train_epochs 3 \
    --learning_rate 5e-5 \
    --bf16 True \
    --use_4bit True
```

### 3. 模型推理

```bash
# 交互式对话
python inference.py \
    --base_model deepseek-ai/deepseek-r1-distill-qwen-32b \
    --lora_model ./output/deepseek32b_lora \
    --mode chat
```

## 💻 硬件配置建议

### 推荐配置（性价比之选）
- **GPU**: NVIDIA RTX 4090 24GB
- **CPU**: AMD Ryzen 9 7950X3D 或 Intel i9-14900K
- **内存**: 128GB DDR5-5600
- **存储**: 1TB PCIe 4.0 SSD + 2TB NVMe SSD
- **预算**: $8,000-10,000

### 最低配置
- **GPU**: NVIDIA RTX 4080 Super 16GB
- **CPU**: Intel i7-13700K
- **内存**: 64GB DDR4-3200
- **存储**: 1TB NVMe SSD
- **预算**: $5,000-6,000

### 专业配置
- **GPU**: NVIDIA A100 40GB
- **CPU**: Intel i9-14900K
- **内存**: 128GB DDR5-5600
- **存储**: 1TB PCIe 4.0 SSD + 2TB NVMe SSD
- **预算**: $15,000-20,000

详细配置说明请查看 [`deepseek32b_lora_setup.md`](deepseek32b_lora_setup.md)

## 🔧 核心特性

### 训练优化
- ✅ **4bit/8bit量化**: 大幅减少显存占用
- ✅ **梯度检查点**: 进一步节省显存
- ✅ **混合精度训练**: BF16加速训练
- ✅ **LORA微调**: 高效参数更新
- ✅ **FlashAttention**: 优化注意力计算

### 易用性
- ✅ **一键安装脚本**: 自动检测环境并安装依赖
- ✅ **简化训练脚本**: 新手友好的训练接口
- ✅ **交互式推理**: 支持对话模式
- ✅ **批量推理**: 支持批量处理
- ✅ **详细文档**: 完整的使用指南

### 兼容性
- ✅ **多GPU支持**: 支持单卡和多卡训练
- ✅ **DeepSpeed集成**: 支持大规模分布式训练
- ✅ **多平台支持**: Linux/Windows/macOS
- ✅ **云平台适配**: AWS/GCP/Azure

## 📊 性能参考

### 显存使用情况
| 配置 | 显存占用 | 适用GPU |
|------|----------|---------|
| FP16 + LORA | ~45-55GB | A100 40GB+ |
| INT8 + LORA | ~28-32GB | RTX 3090双卡 |
| INT4 + LORA | ~18-22GB | RTX 4090 |

### 训练时间估算
| GPU配置 | 1000样本 | 10000样本 |
|---------|----------|-----------|
| RTX 4090 | ~2小时 | ~20小时 |
| RTX 3090双卡 | ~1.5小时 | ~15小时 |
| A100 40GB | ~1小时 | ~10小时 |

## 📚 详细文档

- **[硬件配置指南](deepseek32b_lora_setup.md)**: 详细的硬件选择和配置建议
- **[安装使用指南](setup_guide.md)**: 从环境搭建到模型部署的完整流程
- **[训练脚本说明](#训练脚本)**: 训练参数和优化技巧
- **[推理脚本说明](#推理脚本)**: 模型推理和服务化部署

## 🛠 训练脚本

### simple_lora_train.py
适合新手使用的简化训练脚本，内置合理的默认参数：

```python
# 主要特性
- 自动创建示例数据
- 智能显存优化
- 简单的参数配置
- 内置测试功能
```

### deepseek32b_lora_training.py
功能完整的专业训练脚本：

```python
# 主要特性
- 完整的参数配置
- 支持多种数据格式
- 高级优化选项
- 详细的训练日志
```

## 🔮 推理脚本

### inference.py
多功能推理脚本，支持多种使用模式：

```bash
# 交互式对话
python inference.py --mode chat

# 单次推理
python inference.py --mode single --prompt "你的问题"

# 批量推理
python inference.py --mode batch --input_file questions.json
```

## ⚠️ 注意事项

1. **显存是关键瓶颈** - 优先考虑GPU显存容量
2. **训练数据质量很重要** - 确保数据格式正确且质量高
3. **合理设置训练参数** - 根据硬件配置调整batch size等参数
4. **监控训练过程** - 及时发现和解决训练问题
5. **定期保存检查点** - 避免训练中断导致的损失

## 🤝 技术支持

如果您在使用过程中遇到问题，请检查：

1. **环境配置**: 确保Python版本、CUDA版本正确
2. **依赖安装**: 确保所有依赖包正确安装
3. **数据格式**: 确保训练数据格式正确
4. **硬件资源**: 确保显存、内存充足
5. **网络连接**: 确保可以正常下载模型

## 📈 进阶使用

### 多GPU训练
```bash
torchrun --nproc_per_node=2 deepseek32b_lora_training.py [参数]
```

### DeepSpeed训练
```bash
deepspeed deepseek32b_lora_training.py --deepspeed ds_config.json
```

### 模型合并和部署
```python
# 合并LORA权重
from peft import PeftModel
base_model = AutoModelForCausalLM.from_pretrained(base_model_path)
model = PeftModel.from_pretrained(base_model, lora_path)
merged_model = model.merge_and_unload()
merged_model.save_pretrained("./merged_model")
```

---

**祝您训练顺利！如果这个解决方案对您有帮助，请不要忘记⭐收藏！**