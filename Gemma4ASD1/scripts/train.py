import os
import argparse
import torch

# Disable the MPS allocator warmup that causes the 9.5GB buffer error
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer, SFTConfig

def train(data_path, model_id, output_dir, epochs, batch_size, lr):
    print(f"Loading model: {model_id}")
    
    # Check for MPS (Metal Performance Shaders) on Mac
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Load model with memory-efficient settings
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map={"": device},
        trust_remote_code=True
    )
    
    # Enable gradient checkpointing to save memory
    model.gradient_checkpointing_enable()

    # LoRA Configuration
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    # Load dataset
    dataset = load_dataset("json", data_files=data_path, split="train")
    
    def format_prompts(example):
        output = []
        for i in range(len(example['instruction'])):
            text = f"### Instruction:\n{example['instruction'][i]}\n\n### Response:\n{example['output'][i]}"
            output.append(text)
        return output

    # Training Arguments
    training_args = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=4,
        learning_rate=lr,
        logging_steps=1,
        save_strategy="epoch",
        fp16=True if device == "mps" else False,
        bf16=False,
        push_to_hub=False,
        report_to="none",
        dataset_text_field="text",
        max_length=1024,
    )

    # Trainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
        args=training_args,
    )

    print("Starting training...")
    trainer.train()

    # Save the adapter
    print(f"Saving adapter to {output_dir}")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("Done!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="processed/finetune.jsonl")
    parser.add_argument("--model", default="google/gemma-4-E2B-it")
    parser.add_argument("--output", default="models/adapter")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()

    train(args.data, args.model, args.output, args.epochs, args.batch_size, args.lr)
