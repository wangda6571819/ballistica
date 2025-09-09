#!/usr/bin/env python3
"""
微调后模型推理测试脚本
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import argparse


def load_model_and_tokenizer(base_model_path: str, lora_path: str):
    """加载基础模型和LoRA权重"""
    print("加载基础模型...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    
    # 设置pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 加载基础模型
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    
    print("加载LoRA权重...")
    # 加载LoRA权重
    model = PeftModel.from_pretrained(base_model, lora_path)
    model.eval()
    
    return model, tokenizer


def generate_response(model, tokenizer, instruction: str, input_text: str = "", max_length: int = 512):
    """生成回复"""
    # 构建提示
    if input_text:
        prompt = f"### 指令:\n{instruction}\n\n### 输入:\n{input_text}\n\n### 回答:\n"
    else:
        prompt = f"### 指令:\n{instruction}\n\n### 回答:\n"
    
    # 编码输入
    inputs = tokenizer.encode(prompt, return_tensors="pt").to(model.device)
    
    # 生成回复
    with torch.no_grad():
        outputs = model.generate(
            inputs,
            max_length=max_length,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    
    # 解码输出
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # 提取回答部分
    answer_start = response.find("### 回答:\n") + len("### 回答:\n")
    answer = response[answer_start:].strip()
    
    return answer


def interactive_chat(model, tokenizer):
    """交互式对话"""
    print("开始交互式对话（输入'quit'退出）:")
    
    while True:
        instruction = input("\n请输入指令: ").strip()
        if instruction.lower() in ['quit', 'exit', '退出']:
            break
        
        input_text = input("请输入额外信息（可选，直接回车跳过）: ").strip()
        
        print("生成回复中...")
        response = generate_response(model, tokenizer, instruction, input_text)
        print(f"回复: {response}")


def batch_test(model, tokenizer):
    """批量测试"""
    test_cases = [
        {
            "instruction": "请解释什么是机器学习",
            "input": "",
        },
        {
            "instruction": "根据以下信息总结要点",
            "input": "深度学习是机器学习的一个子领域，它基于人工神经网络，特别是深层神经网络。深度学习在图像识别、自然语言处理、语音识别等领域取得了显著成果。",
        },
        {
            "instruction": "请写一个简单的Python函数",
            "input": "计算两个数的最大公约数",
        },
    ]
    
    print("开始批量测试...")
    for i, case in enumerate(test_cases, 1):
        print(f"\n=== 测试用例 {i} ===")
        print(f"指令: {case['instruction']}")
        if case['input']:
            print(f"输入: {case['input']}")
        
        response = generate_response(model, tokenizer, case['instruction'], case['input'])
        print(f"回复: {response}")


def main():
    parser = argparse.ArgumentParser(description="微调模型推理测试")
    parser.add_argument("--base_model", type=str, required=True, help="基础模型路径")
    parser.add_argument("--lora_path", type=str, required=True, help="LoRA权重路径")
    parser.add_argument("--mode", type=str, choices=["interactive", "batch"], default="interactive", help="测试模式")
    parser.add_argument("--max_length", type=int, default=512, help="最大生成长度")
    
    args = parser.parse_args()
    
    # 加载模型
    model, tokenizer = load_model_and_tokenizer(args.base_model, args.lora_path)
    
    # 运行测试
    if args.mode == "interactive":
        interactive_chat(model, tokenizer)
    else:
        batch_test(model, tokenizer)


if __name__ == "__main__":
    main()