#!/bin/bash

# DeepSeek 32B LoRA 微调环境配置脚本

set -e

echo "=== 配置 DeepSeek 32B LoRA 微调环境 ==="

# 检查系统信息
echo "系统信息:"
uname -a
echo ""

# 检查GPU
echo "检查GPU状态:"
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi
else
    echo "警告: 未检测到NVIDIA GPU或nvidia-smi命令"
fi
echo ""

# 检查CUDA版本
echo "CUDA版本:"
if command -v nvcc &> /dev/null; then
    nvcc --version
else
    echo "警告: 未安装CUDA或nvcc不在PATH中"
fi
echo ""

# 创建Python虚拟环境
echo "创建Python虚拟环境..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "虚拟环境创建完成"
else
    echo "虚拟环境已存在"
fi

# 激活虚拟环境
echo "激活虚拟环境..."
source venv/bin/activate

# 升级pip
echo "升级pip..."
pip install --upgrade pip

# 安装PyTorch (根据CUDA版本选择)
echo "安装PyTorch..."
# CUDA 11.8版本
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 或者使用CUDA 12.1版本 (取消注释下面的行)
# pip install torch torchvision torchaudio

# 安装其他依赖
echo "安装其他依赖包..."
pip install -r requirements.txt

# 验证安装
echo "验证PyTorch安装..."
python -c "import torch; print(f'PyTorch版本: {torch.__version__}'); print(f'CUDA可用: {torch.cuda.is_available()}'); print(f'CUDA设备数量: {torch.cuda.device_count()}')"

echo "验证transformers安装..."
python -c "import transformers; print(f'Transformers版本: {transformers.__version__}')"

echo "验证PEFT安装..."
python -c "import peft; print(f'PEFT版本: {peft.__version__}')"

# 设置环境变量
echo "设置环境变量..."
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

# 创建必要目录
echo "创建目录结构..."
mkdir -p data
mkdir -p output
mkdir -p logs

echo "环境配置完成！"
echo ""
echo "使用说明:"
echo "1. 激活虚拟环境: source venv/bin/activate"
echo "2. 准备训练数据: python data_preparation.py"
echo "3. 开始训练: ./run_training.sh"
echo "4. 测试模型: python inference_test.py --base_model <model_path> --lora_path ./output"