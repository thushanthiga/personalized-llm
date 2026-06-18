import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_from_disk
import os

def train():
    # Phi-3.5 is already in your cache and ready to go!
    model_id = "microsoft/Phi-3.5-mini-instruct"
    dataset_path = "./processed_dataset_split"
    output_dir = "./phi35_code_review_lora"

    print(f"Loading model {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token

    # Load Dataset
    dataset = load_from_disk(dataset_path)

    def tokenize_function(examples):
        return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=512)

    tokenized_datasets = dataset.map(tokenize_function, batched=True)

    # Load Model with MPS (Mac GPU) support
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map="auto"
    )

    # LoRA Configuration
    config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, config)

    # Training Arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        num_train_epochs=1,
        max_steps=100, # Quick run to get you started
        logging_steps=10,
        save_steps=50,
        eval_strategy="no",
        fp16=False,
        bf16=False, # Standard float16 for MPS
        push_to_hub=False,
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )

    print("Starting training on Mac GPU...")
    trainer.train()
    
    print(f"Training complete! Model saved to {output_dir}")
    model.save_pretrained(output_dir)

if __name__ == "__main__":
    train()
