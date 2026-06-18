import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, TrainingArguments, Trainer, DataCollatorForSeq2Seq
from datasets import load_from_disk
import os

def train():
    model_id = "Salesforce/codet5p-220m"
    dataset_path = "./processed_dataset"
    output_dir = "./codet5_code_review"

    # 1. Load Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    # 2. Load Dataset
    dataset = load_from_disk(dataset_path)

    def preprocess_function(examples):
        inputs = examples["input_text"]
        targets = examples["target_text"]
        model_inputs = tokenizer(inputs, max_length=512, truncation=True, padding="max_length")

        with tokenizer.as_target_tokenizer():
            labels = tokenizer(targets, max_length=128, truncation=True, padding="max_length")

        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized_datasets = dataset.map(preprocess_function, batched=True, remove_columns=dataset["train"].column_names)

    # 3. Load Model
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")

    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=torch.float32 # CodeT5+ 220m is small, float32 is fine
    ).to(device)

    # 4. Training Arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=2,
        learning_rate=5e-5,
        num_train_epochs=3,
        logging_steps=10,
        save_steps=500,
        eval_strategy="epoch",
        save_total_limit=2,
        fp16=False,
        bf16=False, # Standard T5 often prefers float32 or fp16, but MPS + bf16 can be tricky
        report_to="none"
    )

    # 5. Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["test"],
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
    )

    # 6. Start Training
    print("Starting training...")
    trainer.train()

    # 7. Save Model
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Model saved to {output_dir}")

if __name__ == "__main__":
    if not os.path.exists("./processed_dataset"):
        print("Please run prepare_data.py first.")
    else:
        train()
        train()
