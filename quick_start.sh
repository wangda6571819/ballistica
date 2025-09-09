#!/bin/bash

# DeepSeek-32B LORA微调快速启动脚本
# 自动检测环境并安装依赖

set -e  # 遇到错误时退出

echo "=========================================="
echo "DeepSeek-32B LORA微调环境配置脚本"
echo "=========================================="

# 检查Python版本
python_version=$(python3 --version 2>&1 | grep -oP '\d+\.\d+')
echo "检测到Python版本: $python_version"

if [[ $(echo "$python_version < 3.9" | bc -l) -eq 1 ]]; then
    echo "错误: Python版本需要3.9或更高，当前版本: $python_version"
    exit 1
fi

# 检查CUDA是否可用
if command -v nvidia-smi &> /dev/null; then
    echo "检测到NVIDIA GPU:"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits
    cuda_available=true
else
    echo "警告: 未检测到NVIDIA GPU或驱动"
    cuda_available=false
fi

# 检查是否在虚拟环境中
if [[ "$VIRTUAL_ENV" != "" ]]; then
    echo "检测到虚拟环境: $VIRTUAL_ENV"
else
    echo "警告: 建议在虚拟环境中运行"
    read -p "是否继续? (y/N): " continue_choice
    if [[ $continue_choice != "y" && $continue_choice != "Y" ]]; then
        echo "退出安装"
        exit 1
    fi
fi

# 更新pip
echo "更新pip..."
python3 -m pip install --upgrade pip

# 安装PyTorch
echo "安装PyTorch..."
if [[ $cuda_available == true ]]; then
    # 检测CUDA版本
    cuda_version=$(nvidia-smi | grep -oP 'CUDA Version: \K\d+\.\d+')
    echo "检测到CUDA版本: $cuda_version"
    
    if [[ $(echo "$cuda_version >= 12.1" | bc -l) -eq 1 ]]; then
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    elif [[ $(echo "$cuda_version >= 11.8" | bc -l) -eq 1 ]]; then
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
    else
        echo "警告: CUDA版本过低，安装CPU版本PyTorch"
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
    fi
else
    echo "安装CPU版本PyTorch"
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
fi

# 验证PyTorch安装
echo "验证PyTorch安装..."
python3 -c "import torch; print(f'PyTorch版本: {torch.__version__}'); print(f'CUDA可用: {torch.cuda.is_available()}'); print(f'GPU数量: {torch.cuda.device_count()}')"

# 安装其他依赖
echo "安装其他依赖..."
pip install transformers>=4.35.0 tokenizers>=0.15.0 datasets>=2.14.0 accelerate>=0.24.0
pip install peft>=0.6.0 bitsandbytes>=0.41.0
pip install numpy pandas scikit-learn tqdm

# 尝试安装flash-attention（可选）
echo "尝试安装flash-attention（可能需要较长时间）..."
if [[ $cuda_available == true ]]; then
    pip install flash-attn --no-build-isolation || echo "flash-attention安装失败，跳过（不影响基本功能）"
else
    echo "跳过flash-attention安装（需要GPU）"
fi

# 创建必要的目录
echo "创建目录结构..."
mkdir -p data
mkdir -p output
mkdir -p logs

# 创建示例数据
echo "创建示例训练数据..."
cat > data/train.json << 'EOF'
[
  {
    "instruction": "请解释什么是人工智能",
    "input": "",
    "output": "人工智能（Artificial Intelligence，AI）是计算机科学的一个分支，致力于创建能够执行通常需要人类智能的任务的机器和系统。这包括学习、推理、问题解决、感知、语言理解等能力。AI系统通过算法和数据来模拟人类的认知功能，从而能够在各种应用领域中自主地完成复杂任务。"
  },
  {
    "instruction": "深度学习和机器学习有什么区别？",
    "input": "",
    "output": "机器学习是人工智能的一个子集，而深度学习又是机器学习的一个子集。机器学习使用算法来解析数据、从中学习，然后对新数据做出预测或决策。深度学习则使用人工神经网络，特别是深度神经网络（具有多个隐藏层），来模拟人脑的工作方式。深度学习在图像识别、自然语言处理等领域表现尤为出色，但需要大量的数据和计算资源。"
  },
  {
    "instruction": "什么是LORA微调？",
    "input": "",
    "output": "LORA（Low-Rank Adaptation）是一种高效的大语言模型微调方法。它通过在原模型的权重矩阵旁边添加低秩矩阵来实现微调，而不是更新整个模型的参数。这种方法大大减少了需要训练的参数数量，降低了计算和存储需求，同时保持了良好的微调效果。LORA特别适合在资源受限的环境下对大型模型进行任务特定的微调。"
  }
]
EOF

echo "示例数据已创建: data/train.json"

# 检查模型是否可以访问
echo "检查模型访问..."
python3 -c "
from transformers import AutoTokenizer
try:
    tokenizer = AutoTokenizer.from_pretrained('deepseek-ai/deepseek-r1-distill-qwen-32b', trust_remote_code=True)
    print('✓ 模型可以正常访问')
except Exception as e:
    print(f'✗ 模型访问失败: {e}')
    print('提示: 可能需要设置HuggingFace token或使用镜像源')
"

# 显存检查和建议
if [[ $cuda_available == true ]]; then
    echo "=========================================="
    echo "GPU显存检查和配置建议"
    echo "=========================================="
    
    # 获取GPU显存信息
    gpu_memory=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
    echo "GPU显存: ${gpu_memory}MB"
    
    if [[ $gpu_memory -ge 40000 ]]; then
        echo "✓ 显存充足，推荐配置:"
        echo "  - batch_size: 2"
        echo "  - gradient_accumulation_steps: 16" 
        echo "  - 可以使用INT8量化"
    elif [[ $gpu_memory -ge 24000 ]]; then
        echo "✓ 显存适中，推荐配置:"
        echo "  - batch_size: 1"
        echo "  - gradient_accumulation_steps: 32"
        echo "  - 建议使用INT4量化"
    elif [[ $gpu_memory -ge 16000 ]]; then
        echo "⚠ 显存较少，推荐配置:"
        echo "  - batch_size: 1"
        echo "  - gradient_accumulation_steps: 64"
        echo "  - 必须使用INT4量化"
        echo "  - 启用gradient_checkpointing"
    else
        echo "✗ 显存不足，可能无法训练DeepSeek-32B"
        echo "建议:"
        echo "  - 使用更小的模型（如7B版本）"
        echo "  - 或升级GPU硬件"
    fi
fi

echo "=========================================="
echo "安装完成！"
echo "=========================================="
echo "下一步操作:"
echo "1. 准备训练数据（参考 data/train.json 格式）"
echo "2. 运行训练: python simple_lora_train.py"
echo "3. 运行推理: python inference.py --base_model deepseek-ai/deepseek-r1-distill-qwen-32b --mode chat"
echo ""
echo "详细使用说明请查看: setup_guide.md"
echo "硬件配置建议请查看: deepseek32b_lora_setup.md"
echo "=========================================="