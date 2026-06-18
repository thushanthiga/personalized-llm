import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_from_disk
import os
from huggingface_hub import login
from dotenv import load_dotenv

def train():
    load_dotenv()
    token = os.getenv("HF_TOKEN")
    if token:
        login(token=token)
        
    model_id = "google/gemma-3-1b-it"
    dataset_path = "./processed_dataset_split"
    output_dir = "./gemma3_code_review_lora"

    # 1. Load Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token

    # 2. Load Dataset
    dataset = load_from_disk(dataset_path)

    def tokenize_function(examples):
        return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=1024)

    tokenized_datasets = dataset.map(tokenize_function, batched=True, remove_columns=["text"])

    # 3. Load Model
    # Note: On Mac, bitsandbytes (4bit) is not supported. We use float16 or bfloat16.
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16 if torch.backends.mps.is_available() else torch.float32,
        device_map="auto" # This will handle mps
    )

    # 4. LoRA Configuration
    lora_config = LoraConfig(
        r=8,
        lora_alpha=32,
        target_modules=["q_proj", "o_proj", "k_proj", "v_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 5. Training Arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        num_train_epochs=1,
        logging_steps=10,
        save_steps=100,
        eval_strategy="steps",
        eval_steps=100,
        fp16=False, # Use bfloat16 for MPS
        bf16=torch.backends.mps.is_available(),
        push_to_hub=False,
        report_to="none"
    )

    # 6. Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["test"],
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )

    # 7. Start Training
    print("Starting training...")
    trainer.train()

    # 8. Save Model
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Model saved to {output_dir}")

if __name__ == "__main__":
    if not os.path.exists("./processed_dataset"):
        print("Please run prepare_data.py first.")
    else:
        train()
