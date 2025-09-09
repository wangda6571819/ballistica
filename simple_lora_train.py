#!/usr/bin/env python3
"""
简化版 DeepSeek-32B LORA 微调脚本
适合快速开始使用
"""

import torch
import json
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import Dataset
import os

def load_data(file_path):
    """加载训练数据"""
    with open(file_path, 'r', encoding='utf-8') as f:
        if file_path.endswith('.json'):
            return json.load(f)
        else:  # jsonl格式
            return [json.loads(line) for line in f]

def preprocess_data(data, tokenizer, max_length=2048):
    """预处理数据"""
    def format_prompt(example):
        instruction = example.get("instruction", "")
        input_text = example.get("input", "")
        output = example.get("output", "")
        
        if input_text:
            prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n{output}"
        else:
            prompt = f"### Instruction:\n{instruction}\n\n### Response:\n{output}"
        
        return prompt
    
    # 格式化所有数据
    texts = [format_prompt(item) for item in data]
    
    # 分词
    encodings = tokenizer(
        texts,
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors="pt"
    )
    
    # 创建数据集
    dataset = Dataset.from_dict({
        "input_ids": encodings["input_ids"],
        "attention_mask": encodings["attention_mask"],
        "labels": encodings["input_ids"].clone()  # 对于因果语言模型，标签就是input_ids
    })
    
    return dataset

def main():
    """主函数"""
    
    # ==================== 配置参数 ====================
    MODEL_NAME = "deepseek-ai/deepseek-r1-distill-qwen-32b"  # 模型名称
    DATA_PATH = "./data/train.json"  # 训练数据路径
    OUTPUT_DIR = "./output/deepseek32b_lora"  # 输出目录
    MAX_LENGTH = 2048  # 最大序列长度
    
    # LORA参数
    LORA_R = 16
    LORA_ALPHA = 32
    LORA_DROPOUT = 0.05
    
    # 训练参数
    BATCH_SIZE = 1  # 根据显存调整
    GRADIENT_ACCUMULATION_STEPS = 32  # 梯度累积步数
    LEARNING_RATE = 5e-5
    NUM_EPOCHS = 3
    WARMUP_STEPS = 100
    
    # ==================== 设置量化配置 ====================
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    
    # ==================== 加载模型和分词器 ====================
    print("正在加载模型和分词器...")
    
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True
    )
    
    # 准备模型进行量化训练
    model = prepare_model_for_kbit_training(model)
    
    # ==================== 配置LORA ====================
    print("配置LORA...")
    
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # ==================== 加载和预处理数据 ====================
    print("加载数据...")
    
    if not os.path.exists(DATA_PATH):
        print(f"数据文件不存在: {DATA_PATH}")
        print("请准备训练数据，格式如下:")
        sample_data = [
            {
                "instruction": "请解释什么是人工智能",
                "input": "",
                "output": "人工智能（Artificial Intelligence，AI）是计算机科学的一个分支..."
            }
        ]
        os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
        with open(DATA_PATH, 'w', encoding='utf-8') as f:
            json.dump(sample_data, f, ensure_ascii=False, indent=2)
        print(f"已创建示例数据文件: {DATA_PATH}")
        return
    
    data = load_data(DATA_PATH)
    train_dataset = preprocess_data(data, tokenizer, MAX_LENGTH)
    
    print(f"训练样本数: {len(train_dataset)}")
    
    # ==================== 设置训练参数 ====================
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        num_train_epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="cosine",
        warmup_steps=WARMUP_STEPS,
        logging_steps=10,
        save_steps=500,
        save_total_limit=2,
        bf16=True,  # 使用bfloat16混合精度
        dataloader_drop_last=True,
        gradient_checkpointing=True,  # 启用梯度检查点
        report_to=None,  # 禁用wandb等日志记录
        remove_unused_columns=False,
    )
    
    # ==================== 创建数据整理器 ====================
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        label_pad_token_id=-100,
        pad_to_multiple_of=8
    )
    
    # ==================== 创建训练器 ====================
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )
    
    # ==================== 开始训练 ====================
    print("开始训练...")
    trainer.train()
    
    # ==================== 保存模型 ====================
    print("保存模型...")
    trainer.save_model()
    tokenizer.save_pretrained(OUTPUT_DIR)
    
    print(f"训练完成！模型已保存到: {OUTPUT_DIR}")
    
    # ==================== 测试模型 ====================
    print("\n测试训练后的模型...")
    
    # 加载训练后的模型进行测试
    test_prompt = "### Instruction:\n请介绍一下深度学习\n\n### Response:\n"
    inputs = tokenizer.encode(test_prompt, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            inputs,
            max_length=inputs.shape[1] + 200,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print("模型回答:")
    print(response)

if __name__ == "__main__":
    main()