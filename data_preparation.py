#!/usr/bin/env python3
"""
数据准备脚本
将原始数据转换为微调所需的格式
"""

import json
import argparse
from typing import List, Dict


def prepare_alpaca_format(input_file: str, output_file: str):
    """
    将数据转换为Alpaca格式
    每条数据包含: instruction, input (可选), output
    """
    data = []
    
    # 示例数据格式
    examples = [
        {
            "instruction": "请解释什么是人工智能",
            "input": "",
            "output": "人工智能(Artificial Intelligence, AI)是计算机科学的一个分支，致力于创建能够执行通常需要人类智能的任务的系统。这包括学习、推理、问题解决、感知和语言理解等能力。"
        },
        {
            "instruction": "根据给定的信息，总结主要观点",
            "input": "人工智能技术在医疗领域的应用越来越广泛，包括疾病诊断、药物发现、个性化治疗等方面。AI可以帮助医生更准确地诊断疾病，提高治疗效果，降低医疗成本。",
            "output": "主要观点：1. AI在医疗领域应用广泛；2. 主要应用包括疾病诊断、药物发现、个性化治疗；3. 能够提高诊断准确性、治疗效果，降低成本。"
        },
        {
            "instruction": "请写一个Python函数来计算斐波那契数列",
            "input": "",
            "output": "```python\ndef fibonacci(n):\n    if n <= 1:\n        return n\n    else:\n        return fibonacci(n-1) + fibonacci(n-2)\n\n# 更高效的版本\ndef fibonacci_dp(n):\n    if n <= 1:\n        return n\n    \n    a, b = 0, 1\n    for i in range(2, n + 1):\n        a, b = b, a + b\n    return b\n```"
        }
    ]
    
    # 如果有输入文件，读取并转换
    if input_file and input_file != "demo":
        try:
            with open(input_file, 'r', encoding='utf-8') as f:
                raw_data = json.load(f)
            
            # 根据原始数据格式进行转换
            for item in raw_data:
                formatted_item = {
                    "instruction": item.get("instruction", ""),
                    "input": item.get("input", ""),
                    "output": item.get("output", "")
                }
                data.append(formatted_item)
        except FileNotFoundError:
            print(f"文件 {input_file} 不存在，使用示例数据")
            data = examples
    else:
        data = examples
    
    # 保存转换后的数据
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    print(f"数据已保存到 {output_file}")
    print(f"共 {len(data)} 条训练数据")


def prepare_conversation_format(input_file: str, output_file: str):
    """
    将对话数据转换为训练格式
    """
    data = []
    
    # 示例对话数据
    conversations = [
        {
            "instruction": "你好，请介绍一下自己",
            "input": "",
            "output": "你好！我是DeepSeek助手，一个基于人工智能的对话系统。我可以帮助您回答问题、提供信息、协助完成各种任务。有什么我可以帮助您的吗？"
        },
        {
            "instruction": "请帮我写一首关于春天的诗",
            "input": "",
            "output": "春风轻拂绿满枝，\n花开鸟语满园诗。\n暖阳照耀大地新，\n万物复苏展生机。"
        }
    ]
    
    if input_file and input_file != "demo":
        try:
            with open(input_file, 'r', encoding='utf-8') as f:
                raw_data = json.load(f)
            
            for item in raw_data:
                # 处理对话格式数据
                if "conversations" in item:
                    for conv in item["conversations"]:
                        if conv["from"] == "human":
                            instruction = conv["value"]
                        elif conv["from"] == "gpt":
                            output = conv["value"]
                            data.append({
                                "instruction": instruction,
                                "input": "",
                                "output": output
                            })
                else:
                    data.append(item)
        except FileNotFoundError:
            print(f"文件 {input_file} 不存在，使用示例数据")
            data = conversations
    else:
        data = conversations
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    print(f"对话数据已保存到 {output_file}")
    print(f"共 {len(data)} 条训练数据")


def validate_data(file_path: str):
    """验证数据格式"""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    required_fields = ["instruction", "output"]
    optional_fields = ["input"]
    
    for i, item in enumerate(data):
        # 检查必需字段
        for field in required_fields:
            if field not in item:
                print(f"警告: 第 {i+1} 条数据缺少字段 '{field}'")
        
        # 检查数据类型
        if not isinstance(item.get("instruction", ""), str):
            print(f"警告: 第 {i+1} 条数据的 'instruction' 不是字符串")
        
        if not isinstance(item.get("output", ""), str):
            print(f"警告: 第 {i+1} 条数据的 'output' 不是字符串")
    
    print(f"数据验证完成，共 {len(data)} 条数据")


def main():
    parser = argparse.ArgumentParser(description="数据准备工具")
    parser.add_argument("--input_file", type=str, default="demo", help="输入文件路径")
    parser.add_argument("--output_file", type=str, default="./data/train.json", help="输出文件路径")
    parser.add_argument("--format", type=str, choices=["alpaca", "conversation"], default="alpaca", help="数据格式")
    parser.add_argument("--validate", action="store_true", help="验证数据格式")
    
    args = parser.parse_args()
    
    # 创建输出目录
    import os
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    
    if args.validate:
        validate_data(args.output_file)
    else:
        if args.format == "alpaca":
            prepare_alpaca_format(args.input_file, args.output_file)
        elif args.format == "conversation":
            prepare_conversation_format(args.input_file, args.output_file)
        
        # 验证生成的数据
        validate_data(args.output_file)


if __name__ == "__main__":
    main()