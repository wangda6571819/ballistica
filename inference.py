#!/usr/bin/env python3
"""
DeepSeek-32B LORA 微调模型推理脚本
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import argparse
import json

class DeepSeekInference:
    def __init__(self, base_model_path, lora_model_path=None, device="auto"):
        """
        初始化推理类
        
        Args:
            base_model_path: 基础模型路径
            lora_model_path: LORA模型路径（可选）
            device: 设备类型
        """
        self.device = device
        self.load_model(base_model_path, lora_model_path)
    
    def load_model(self, base_model_path, lora_model_path=None):
        """加载模型和分词器"""
        print("正在加载模型...")
        
        # 加载分词器
        self.tokenizer = AutoTokenizer.from_pretrained(
            base_model_path,
            trust_remote_code=True
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # 加载基础模型
        self.model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            torch_dtype=torch.bfloat16,
            device_map=self.device,
            trust_remote_code=True
        )
        
        # 如果提供了LORA模型路径，加载LORA权重
        if lora_model_path:
            print(f"加载LORA权重: {lora_model_path}")
            self.model = PeftModel.from_pretrained(self.model, lora_model_path)
            self.model = self.model.merge_and_unload()  # 合并LORA权重
        
        self.model.eval()
        print("模型加载完成!")
    
    def format_prompt(self, instruction, input_text=""):
        """格式化提示词"""
        if input_text:
            prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
        else:
            prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"
        return prompt
    
    def generate(self, prompt, max_length=512, temperature=0.7, top_p=0.9, do_sample=True):
        """生成回复"""
        # 编码输入
        inputs = self.tokenizer.encode(prompt, return_tensors="pt").to(self.model.device)
        
        # 生成参数
        generation_kwargs = {
            "max_length": inputs.shape[1] + max_length,
            "temperature": temperature,
            "top_p": top_p,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.eos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        
        # 生成回复
        with torch.no_grad():
            outputs = self.model.generate(inputs, **generation_kwargs)
        
        # 解码输出
        full_response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # 提取回复部分（去除原始prompt）
        response = full_response[len(prompt):].strip()
        
        return response
    
    def chat(self):
        """交互式对话"""
        print("DeepSeek-32B 交互式对话 (输入 'quit' 退出)")
        print("-" * 50)
        
        while True:
            try:
                instruction = input("\n请输入指令: ").strip()
                
                if instruction.lower() in ['quit', 'exit', '退出']:
                    print("再见!")
                    break
                
                if not instruction:
                    continue
                
                # 格式化提示词
                prompt = self.format_prompt(instruction)
                
                print("\n正在生成回复...")
                
                # 生成回复
                response = self.generate(prompt)
                
                print(f"\n模型回复:\n{response}")
                print("-" * 50)
                
            except KeyboardInterrupt:
                print("\n\n再见!")
                break
            except Exception as e:
                print(f"错误: {e}")
    
    def batch_inference(self, questions, output_file=None):
        """批量推理"""
        results = []
        
        for i, question in enumerate(questions):
            print(f"处理问题 {i+1}/{len(questions)}: {question[:50]}...")
            
            prompt = self.format_prompt(question)
            response = self.generate(prompt)
            
            result = {
                "question": question,
                "response": response
            }
            results.append(result)
        
        # 保存结果
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"结果已保存到: {output_file}")
        
        return results

def main():
    parser = argparse.ArgumentParser(description="DeepSeek-32B LORA推理")
    parser.add_argument("--base_model", type=str, required=True, help="基础模型路径")
    parser.add_argument("--lora_model", type=str, help="LORA模型路径")
    parser.add_argument("--mode", type=str, choices=["chat", "single", "batch"], default="chat", help="推理模式")
    parser.add_argument("--prompt", type=str, help="单次推理的提示词")
    parser.add_argument("--input_file", type=str, help="批量推理输入文件")
    parser.add_argument("--output_file", type=str, help="批量推理输出文件")
    parser.add_argument("--max_length", type=int, default=512, help="最大生成长度")
    parser.add_argument("--temperature", type=float, default=0.7, help="温度参数")
    parser.add_argument("--top_p", type=float, default=0.9, help="top_p参数")
    
    args = parser.parse_args()
    
    # 初始化推理类
    inference = DeepSeekInference(args.base_model, args.lora_model)
    
    if args.mode == "chat":
        # 交互式对话
        inference.chat()
        
    elif args.mode == "single":
        # 单次推理
        if not args.prompt:
            print("单次推理模式需要提供 --prompt 参数")
            return
        
        prompt = inference.format_prompt(args.prompt)
        response = inference.generate(
            prompt, 
            max_length=args.max_length,
            temperature=args.temperature,
            top_p=args.top_p
        )
        
        print(f"问题: {args.prompt}")
        print(f"回复: {response}")
        
    elif args.mode == "batch":
        # 批量推理
        if not args.input_file:
            print("批量推理模式需要提供 --input_file 参数")
            return
        
        # 读取问题列表
        with open(args.input_file, 'r', encoding='utf-8') as f:
            if args.input_file.endswith('.json'):
                data = json.load(f)
                if isinstance(data, list):
                    questions = data
                else:
                    questions = [item.get("question", item.get("instruction", "")) for item in data]
            else:
                questions = [line.strip() for line in f if line.strip()]
        
        # 批量推理
        results = inference.batch_inference(questions, args.output_file)
        
        # 显示部分结果
        print(f"\n批量推理完成，共处理 {len(results)} 个问题")
        if results:
            print("示例结果:")
            for i, result in enumerate(results[:3]):
                print(f"\n问题 {i+1}: {result['question']}")
                print(f"回复: {result['response'][:100]}...")

if __name__ == "__main__":
    main()