#!/usr/bin/env python3
"""
DeepSeek 32B LoRA 微调脚本
支持多卡训练、量化、梯度检查点等优化技术
"""

import os
import json
import torch
from dataclasses import dataclass, field
from typing import Optional
import transformers
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    HfArgumentParser,
    Trainer,
    TrainingArguments,
    BitsAndBytesConfig,
    set_seed,
)
from peft import (
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    prepare_model_for_kbit_training,
    TaskType,
)
from datasets import load_dataset
import logging

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ModelArguments:
    """模型相关参数"""
    model_name_or_path: Optional[str] = field(
        default="deepseek-ai/deepseek-llm-7b-chat",  # 可以修改为 deepseek-32b
        metadata={"help": "模型路径或HuggingFace模型名称"}
    )
    use_4bit: bool = field(
        default=True,
        metadata={"help": "是否使用4bit量化"}
    )
    use_8bit: bool = field(
        default=False,
        metadata={"help": "是否使用8bit量化"}
    )
    trust_remote_code: bool = field(
        default=True,
        metadata={"help": "是否信任远程代码"}
    )


@dataclass
class DataArguments:
    """数据相关参数"""
    data_path: str = field(
        default="./data/train.json",
        metadata={"help": "训练数据路径"}
    )
    max_length: int = field(
        default=2048,
        metadata={"help": "最大序列长度"}
    )


@dataclass
class LoraArguments:
    """LoRA相关参数"""
    lora_r: int = field(
        default=8,
        metadata={"help": "LoRA注意力维度"}
    )
    lora_alpha: int = field(
        default=32,
        metadata={"help": "LoRA缩放参数"}
    )
    lora_dropout: float = field(
        default=0.1,
        metadata={"help": "LoRA dropout"}
    )
    lora_target_modules: str = field(
        default="q_proj,v_proj,k_proj,o_proj,gate_proj,down_proj,up_proj",
        metadata={"help": "LoRA目标模块，用逗号分隔"}
    )


def create_bnb_config(use_4bit: bool = True, use_8bit: bool = False):
    """创建量化配置"""
    if use_4bit:
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    elif use_8bit:
        return BitsAndBytesConfig(
            load_in_8bit=True,
        )
    return None


def load_model_and_tokenizer(model_args: ModelArguments):
    """加载模型和分词器"""
    # 创建量化配置
    bnb_config = create_bnb_config(model_args.use_4bit, model_args.use_8bit)
    
    # 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        trust_remote_code=model_args.trust_remote_code,
        padding_side="right",
    )
    
    # 设置特殊token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 加载模型
    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=model_args.trust_remote_code,
        torch_dtype=torch.bfloat16,
    )
    
    # 准备模型进行量化训练
    if model_args.use_4bit or model_args.use_8bit:
        model = prepare_model_for_kbit_training(model)
    
    return model, tokenizer


def create_lora_config(lora_args: LoraArguments):
    """创建LoRA配置"""
    target_modules = lora_args.lora_target_modules.split(",")
    
    return LoraConfig(
        r=lora_args.lora_r,
        lora_alpha=lora_args.lora_alpha,
        target_modules=target_modules,
        lora_dropout=lora_args.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )


def preprocess_function(examples, tokenizer, max_length):
    """数据预处理函数"""
    inputs = []
    targets = []
    
    for i in range(len(examples["instruction"])):
        instruction = examples["instruction"][i]
        input_text = examples.get("input", [""] * len(examples["instruction"]))[i]
        output_text = examples["output"][i]
        
        # 构建提示文本
        if input_text:
            prompt = f"### 指令:\n{instruction}\n\n### 输入:\n{input_text}\n\n### 回答:\n"
        else:
            prompt = f"### 指令:\n{instruction}\n\n### 回答:\n"
        
        full_text = prompt + output_text
        
        inputs.append(prompt)
        targets.append(full_text)
    
    # 分词
    model_inputs = tokenizer(
        targets,
        max_length=max_length,
        truncation=True,
        padding=False,
        return_tensors=None,
    )
    
    # 计算labels
    input_ids = model_inputs["input_ids"]
    labels = input_ids.copy()
    
    # 对于每个样本，将prompt部分的label设为-100
    for i, (input_text, target) in enumerate(zip(inputs, targets)):
        prompt_len = len(tokenizer.encode(input_text, add_special_tokens=False))
        labels[i][:prompt_len] = [-100] * prompt_len
    
    model_inputs["labels"] = labels
    return model_inputs


def load_and_preprocess_data(data_args: DataArguments, tokenizer):
    """加载和预处理数据"""
    # 加载数据集
    if data_args.data_path.endswith('.json'):
        dataset = load_dataset('json', data_files=data_args.data_path)['train']
    elif data_args.data_path.endswith('.jsonl'):
        dataset = load_dataset('json', data_files=data_args.data_path, field='train')['train']
    else:
        raise ValueError(f"不支持的数据格式: {data_args.data_path}")
    
    # 预处理数据
    processed_dataset = dataset.map(
        lambda examples: preprocess_function(examples, tokenizer, data_args.max_length),
        batched=True,
        remove_columns=dataset.column_names,
        desc="预处理数据集",
    )
    
    return processed_dataset


class DataCollatorForSupervisedDataset:
    """数据整理器"""
    
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
    
    def __call__(self, instances):
        input_ids = [instance["input_ids"] for instance in instances]
        labels = [instance["labels"] for instance in instances]
        
        # 填充
        input_ids = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(ids) for ids in input_ids],
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(lbls) for lbls in labels],
            batch_first=True,
            padding_value=-100
        )
        
        return {
            "input_ids": input_ids,
            "attention_mask": input_ids.ne(self.tokenizer.pad_token_id),
            "labels": labels,
        }


def main():
    # 解析参数
    parser = HfArgumentParser((ModelArguments, DataArguments, LoraArguments, TrainingArguments))
    model_args, data_args, lora_args, training_args = parser.parse_args_into_dataclasses()
    
    # 设置随机种子
    set_seed(training_args.seed)
    
    # 加载模型和分词器
    logger.info("加载模型和分词器...")
    model, tokenizer = load_model_and_tokenizer(model_args)
    
    # 创建LoRA配置并应用
    logger.info("配置LoRA...")
    lora_config = create_lora_config(lora_args)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # 加载和预处理数据
    logger.info("加载和预处理数据...")
    train_dataset = load_and_preprocess_data(data_args, tokenizer)
    
    # 创建数据整理器
    data_collator = DataCollatorForSupervisedDataset(tokenizer)
    
    # 创建训练器
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )
    
    # 开始训练
    logger.info("开始训练...")
    trainer.train()
    
    # 保存模型
    logger.info("保存模型...")
    trainer.save_model()
    
    # 保存LoRA权重
    model.save_pretrained(training_args.output_dir)
    tokenizer.save_pretrained(training_args.output_dir)


if __name__ == "__main__":
    main()