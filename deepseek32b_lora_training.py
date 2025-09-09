#!/usr/bin/env python3
"""
DeepSeek-32B LORA 微调训练脚本
支持量化、梯度检查点、混合精度训练等优化技术
"""

import os
import torch
import json
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
import transformers
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM, 
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    BitsAndBytesConfig
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType
)
from datasets import Dataset, load_dataset
import logging
from datetime import datetime

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ModelArguments:
    """模型相关参数"""
    model_name_or_path: str = field(
        default="deepseek-ai/deepseek-r1-distill-qwen-32b",
        metadata={"help": "模型路径或HuggingFace模型名称"}
    )
    use_auth_token: Optional[str] = field(
        default=None,
        metadata={"help": "HuggingFace认证token"}
    )
    
@dataclass 
class DataArguments:
    """数据相关参数"""
    data_path: str = field(
        default="./data/train.json",
        metadata={"help": "训练数据路径"}
    )
    eval_data_path: Optional[str] = field(
        default="./data/eval.json", 
        metadata={"help": "验证数据路径"}
    )
    max_seq_length: int = field(
        default=2048,
        metadata={"help": "最大序列长度"}
    )
    
@dataclass
class LoraArguments:
    """LORA相关参数"""
    lora_r: int = field(default=16, metadata={"help": "LORA rank"})
    lora_alpha: int = field(default=32, metadata={"help": "LORA alpha"}) 
    lora_dropout: float = field(default=0.05, metadata={"help": "LORA dropout"})
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        metadata={"help": "LORA目标模块"}
    )

@dataclass
class QuantizationArguments:
    """量化相关参数"""
    use_4bit: bool = field(default=True, metadata={"help": "使用4bit量化"})
    use_8bit: bool = field(default=False, metadata={"help": "使用8bit量化"}) 
    bnb_4bit_compute_dtype: str = field(default="bfloat16", metadata={"help": "4bit计算数据类型"})
    bnb_4bit_quant_type: str = field(default="nf4", metadata={"help": "4bit量化类型"})
    bnb_4bit_use_double_quant: bool = field(default=True, metadata={"help": "使用双重量化"})

class DeepSeekDataset:
    """数据集处理类"""
    
    def __init__(self, tokenizer, data_path: str, max_length: int = 2048):
        self.tokenizer = tokenizer
        self.data_path = data_path
        self.max_length = max_length
        
    def load_data(self):
        """加载训练数据"""
        if self.data_path.endswith('.json'):
            with open(self.data_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        else:
            # 支持其他格式，如jsonl
            data = []
            with open(self.data_path, 'r', encoding='utf-8') as f:
                for line in f:
                    data.append(json.loads(line.strip()))
        
        return data
    
    def preprocess_function(self, examples):
        """数据预处理函数"""
        # 假设数据格式为 {"instruction": "...", "input": "...", "output": "..."}
        inputs = []
        targets = []
        
        for example in examples:
            instruction = example.get("instruction", "")
            input_text = example.get("input", "")
            output_text = example.get("output", "")
            
            # 构建prompt
            if input_text:
                prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
            else:
                prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"
            
            full_text = prompt + output_text
            
            inputs.append(prompt)
            targets.append(full_text)
        
        # 分词
        model_inputs = self.tokenizer(
            targets,
            max_length=self.max_length,
            padding=True,
            truncation=True,
            return_tensors="pt"
        )
        
        # 计算标签，忽略prompt部分
        labels = model_inputs["input_ids"].clone()
        for i, (prompt, target) in enumerate(zip(inputs, targets)):
            prompt_len = len(self.tokenizer.encode(prompt, add_special_tokens=False))
            labels[i, :prompt_len] = -100  # 忽略prompt部分的loss
            
        model_inputs["labels"] = labels
        return model_inputs
    
    def get_dataset(self):
        """获取处理后的数据集"""
        data = self.load_data()
        dataset = Dataset.from_list(data)
        processed_dataset = dataset.map(
            lambda x: self.preprocess_function([x]),
            batched=False,
            remove_columns=dataset.column_names
        )
        return processed_dataset

def setup_model_and_tokenizer(model_args, quant_args):
    """设置模型和分词器"""
    
    # 配置量化
    if quant_args.use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=quant_args.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=getattr(torch, quant_args.bnb_4bit_compute_dtype),
            bnb_4bit_use_double_quant=quant_args.bnb_4bit_use_double_quant,
        )
    elif quant_args.use_8bit:
        bnb_config = BitsAndBytesConfig(load_in_8bit=True)
    else:
        bnb_config = None
    
    # 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        use_auth_token=model_args.use_auth_token,
        trust_remote_code=True
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 加载模型
    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        use_auth_token=model_args.use_auth_token,
        trust_remote_code=True
    )
    
    # 准备模型用于量化训练
    if bnb_config is not None:
        model = prepare_model_for_kbit_training(model)
    
    return model, tokenizer

def setup_lora(model, lora_args):
    """设置LORA配置"""
    lora_config = LoraConfig(
        r=lora_args.lora_r,
        lora_alpha=lora_args.lora_alpha,
        target_modules=lora_args.lora_target_modules,
        lora_dropout=lora_args.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    return model

def create_trainer(model, tokenizer, train_dataset, eval_dataset, training_args):
    """创建训练器"""
    
    # 数据整理器
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        label_pad_token_id=-100,
        pad_to_multiple_of=8
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )
    
    return trainer

def main():
    """主训练函数"""
    
    # 解析参数
    parser = transformers.HfArgumentParser((
        ModelArguments, 
        DataArguments, 
        LoraArguments,
        QuantizationArguments,
        TrainingArguments
    ))
    
    model_args, data_args, lora_args, quant_args, training_args = parser.parse_args_into_dataclasses()
    
    # 设置输出目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if not training_args.output_dir:
        training_args.output_dir = f"./output/deepseek32b_lora_{timestamp}"
    
    # 创建输出目录
    os.makedirs(training_args.output_dir, exist_ok=True)
    
    logger.info(f"输出目录: {training_args.output_dir}")
    
    # 设置模型和分词器
    logger.info("加载模型和分词器...")
    model, tokenizer = setup_model_and_tokenizer(model_args, quant_args)
    
    # 设置LORA
    logger.info("配置LORA...")
    model = setup_lora(model, lora_args)
    
    # 加载数据集
    logger.info("加载数据集...")
    dataset_processor = DeepSeekDataset(tokenizer, data_args.data_path, data_args.max_seq_length)
    train_dataset = dataset_processor.get_dataset()
    
    eval_dataset = None
    if data_args.eval_data_path and os.path.exists(data_args.eval_data_path):
        eval_processor = DeepSeekDataset(tokenizer, data_args.eval_data_path, data_args.max_seq_length)
        eval_dataset = eval_processor.get_dataset()
    
    logger.info(f"训练样本数: {len(train_dataset)}")
    if eval_dataset:
        logger.info(f"验证样本数: {len(eval_dataset)}")
    
    # 创建训练器
    logger.info("创建训练器...")
    trainer = create_trainer(model, tokenizer, train_dataset, eval_dataset, training_args)
    
    # 开始训练
    logger.info("开始训练...")
    trainer.train()
    
    # 保存模型
    logger.info("保存模型...")
    trainer.save_model()
    tokenizer.save_pretrained(training_args.output_dir)
    
    # 保存训练配置
    config_dict = {
        "model_args": model_args.__dict__,
        "data_args": data_args.__dict__, 
        "lora_args": lora_args.__dict__,
        "quant_args": quant_args.__dict__,
        "training_args": training_args.to_dict()
    }
    
    with open(os.path.join(training_args.output_dir, "training_config.json"), "w") as f:
        json.dump(config_dict, f, indent=2, ensure_ascii=False)
    
    logger.info("训练完成!")

if __name__ == "__main__":
    main()