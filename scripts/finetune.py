"""
Fine-tuning Script (LoRA / QLoRA)
==================================
Fine-tunes a small local model on your distilled Q&A dataset.
Uses PEFT (LoRA) for parameter-efficient fine-tuning — works on consumer GPUs.

Supported base models:
  - meta-llama/Llama-3.2-1B-Instruct
  - microsoft/Phi-3.5-mini-instruct
  - mistralai/Mistral-7B-Instruct-v0.3
  - Qwen/Qwen2.5-1.5B-Instruct
  - Any HuggingFace causal LM

Usage:
  python finetune.py --data data/processed/finetune_data.jsonl \\
                     --model microsoft/Phi-3.5-mini-instruct \\
                     --output models/my-finetuned-model \\
                     --epochs 3

Requirements:
  pip install transformers peft datasets accelerate bitsandbytes trl
"""

import argparse
import json
import os
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer


# ── Dataset loading ───────────────────────────────────────────────────────────

def load_jsonl_dataset(path: str) -> Dataset:
    """Load Alpaca-format JSONL into HuggingFace Dataset."""
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return Dataset.from_list(records)


def format_alpaca(example: dict) -> dict:
    """Format as instruction-following prompt."""
    instruction = example.get("instruction", "")
    inp = example.get("input", "")
    output = example.get("output", "")

    if inp:
        prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{inp}\n\n### Response:\n{output}"
    else:
        prompt = f"### Instruction:\n{instruction}\n\n### Response:\n{output}"

    return {"text": prompt}


# ── Fine-tuning ───────────────────────────────────────────────────────────────

def finetune(
    data_path: str,
    base_model: str,
    output_dir: str,
    epochs: int = 3,
    batch_size: int = 4,
    lr: float = 2e-4,
    max_seq_len: int = 1024,
    use_4bit: bool = True,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
):
    print(f"Base model : {base_model}")
    print(f"Data       : {data_path}")
    print(f"Output     : {output_dir}")
    print(f"Epochs     : {epochs}")
    print(f"4-bit QLoRA: {use_4bit}")
    print()

    # ── Load dataset
    dataset = load_jsonl_dataset(data_path)
    dataset = dataset.map(format_alpaca, remove_columns=dataset.column_names)
    print(f"Dataset size: {len(dataset)} examples")

    # ── Quantization config (QLoRA)
    bnb_config = None
    if use_4bit and torch.cuda.is_available():
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    # ── Load tokenizer & model
    print(f"Loading {base_model}...")
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Use float16 for MPS compatibility and memory efficiency on 8GB Macs
    model_dtype = torch.float16 
    
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=False,
        torch_dtype=model_dtype,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable() # Critical for 8GB RAM

    # ── LoRA config
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],  # standard for most LLMs
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ── Training args
    os.makedirs(output_dir, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=16 if batch_size == 1 else 4,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        fp16=True, # Recommended for MPS
        bf16=False,
        gradient_checkpointing=True,
        logging_steps=1,
        save_strategy="epoch",
        optim="adamw_torch",
        report_to="none",
        dataloader_num_workers=0,
    )

    # ── Trainer
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=training_args,
        dataset_text_field="text",
        max_seq_length=max_seq_len,
        packing=False,
    )

    print("\nStarting fine-tuning...\n")
    trainer.train()

    # ── Save
    print(f"\nSaving adapter to {output_dir}...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"✓ Done. Model saved to {output_dir}")
    print()
    print("Next steps:")
    print(f"  1. Merge LoRA adapter:  python merge_lora.py --base {base_model} --adapter {output_dir}")
    print(f"  2. Convert to GGUF:     llama.cpp/convert.py {output_dir}/merged --outtype q4_k_m")
    print(f"  3. Load in Ollama:      ollama create my-model -f Modelfile")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to finetune_data.jsonl")
    parser.add_argument("--model", default="microsoft/Phi-3.5-mini-instruct",
                        help="HuggingFace base model ID")
    parser.add_argument("--output", default="models/finetuned", help="Output directory")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--no-4bit", action="store_true", default=True, help="Disable 4-bit quantization (Default on Mac)")
    parser.add_argument("--lora-r", type=int, default=16)
    args = parser.parse_args()

    finetune(
        data_path=args.data,
        base_model=args.model,
        output_dir=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_seq_len=args.max_seq_len,
        use_4bit=not args.no_4bit,
        lora_r=args.lora_r,
    )
