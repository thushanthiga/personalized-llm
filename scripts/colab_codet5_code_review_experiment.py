"""
Colab-ready CodeT5+ fine-tuning script for code review generation.

How to use in Google Colab:
1. Upload this file to Colab or paste it into a notebook cell.
2. Set DATA_FILE / OUTPUT_DIR in the CONFIG section if needed.
3. Run: `python colab_codet5_code_review_experiment.py`

The script will:
- mount Google Drive when running in Colab
- read your training JSONL
- split train/validation/test sets
- evaluate a baseline model
- fine-tune Salesforce/codet5p-220m
- evaluate the fine-tuned model
- save the model, metrics, charts, and a report-ready markdown summary to Drive
"""

from __future__ import annotations

import gc
import json
import os
import pickle
import random
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple


def ensure_packages() -> None:
    packages = [
        "transformers==4.46.3",
        "tokenizers==0.20.3",
        "sentencepiece==0.1.99",
        "accelerate==1.1.1",
        "datasets",
        "evaluate",
        "rouge_score",
        "scikit-learn",
        "pandas",
        "matplotlib",
    ]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *packages])


ensure_packages()

import evaluate
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)


def maybe_mount_drive() -> None:
    try:
        from google.colab import drive  # type: ignore

        drive.mount("/content/drive", force_remount=False)
    except Exception:
        pass


maybe_mount_drive()


@dataclass
class Config:
    model_name: str = "Salesforce/codet5p-220m"
    data_file: str = "/content/drive/MyDrive/training_data.jsonl"
    output_dir: str = "/content/drive/MyDrive/codet5p_code_review_results"
    max_input: int = 512
    max_target: int = 128
    batch_size: int = 8
    epochs: int = 10
    learning_rate: float = 5e-5
    baseline_eval_size: int = 100
    seed: int = 42


CFG = Config()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_jsonl_records(path: str) -> Tuple[List[Dict[str, str]], int]:
    records: List[Dict[str, str]] = []
    skipped = 0
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                text = record.get("text", "")
                if "### Review comment:" not in text:
                    skipped += 1
                    continue
                prompt, target = text.split("### Review comment:", 1)
                prompt = prompt.strip()
                target = target.strip()
                if len(prompt) > 10 and len(target) > 5:
                    records.append({"input": prompt, "target": target})
                else:
                    skipped += 1
            except Exception:
                skipped += 1
    return records, skipped


def summarize_dataset(records: List[Dict[str, str]]) -> Dict[str, float]:
    input_lengths = [len(x["input"]) for x in records]
    target_lengths = [len(x["target"]) for x in records]
    return {
        "total_samples": len(records),
        "avg_input_chars": float(np.mean(input_lengths)),
        "median_input_chars": float(np.median(input_lengths)),
        "avg_target_chars": float(np.mean(target_lengths)),
        "median_target_chars": float(np.median(target_lengths)),
        "max_input_chars": int(np.max(input_lengths)),
        "max_target_chars": int(np.max(target_lengths)),
    }


def build_datasets(
    records: List[Dict[str, str]],
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], List[Dict[str, str]]]:
    train_data, temp_data = train_test_split(records, test_size=0.2, random_state=CFG.seed)
    val_data, test_data = train_test_split(temp_data, test_size=0.5, random_state=CFG.seed)
    return train_data, val_data, test_data


def tokenize_dataset(
    tokenizer: AutoTokenizer,
    records: List[Dict[str, str]],
    max_input: int,
    max_target: int,
) -> Dataset:
    dataset = Dataset.from_list(records)

    def tokenize(batch: Dict[str, List[str]]) -> Dict[str, List[List[int]]]:
        model_inputs = tokenizer(
            batch["input"],
            max_length=max_input,
            truncation=True,
            padding="max_length",
        )
        labels = tokenizer(
            text_target=batch["target"],
            max_length=max_target,
            truncation=True,
            padding="max_length",
        )
        model_inputs["labels"] = [
            [(token if token != tokenizer.pad_token_id else -100) for token in label]
            for label in labels["input_ids"]
        ]
        return model_inputs

    return dataset.map(tokenize, batched=True, remove_columns=["input", "target"])


def decode_predictions(tokenizer: AutoTokenizer, predictions: np.ndarray) -> List[str]:
    safe_predictions = np.where(
        (predictions >= 0) & (predictions < tokenizer.vocab_size),
        predictions,
        tokenizer.pad_token_id,
    )
    return tokenizer.batch_decode(safe_predictions, skip_special_tokens=True)


def compute_metrics_builder(tokenizer: AutoTokenizer):
    rouge = evaluate.load("rouge")
    bleu = evaluate.load("bleu")

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        if isinstance(predictions, tuple):
            predictions = predictions[0]

        decoded_preds = decode_predictions(tokenizer, predictions)
        safe_labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(safe_labels, skip_special_tokens=True)

        rouge_result = rouge.compute(
            predictions=decoded_preds,
            references=decoded_labels,
            use_stemmer=True,
        )
        bleu_result = bleu.compute(
            predictions=decoded_preds,
            references=[[ref] for ref in decoded_labels],
        )
        return {
            "rouge1": round(rouge_result["rouge1"], 4),
            "rouge2": round(rouge_result["rouge2"], 4),
            "rougeL": round(rouge_result["rougeL"], 4),
            "bleu": round(bleu_result["bleu"], 4),
        }

    return compute_metrics


def clean_metric_dict(results: Dict[str, float]) -> Dict[str, float]:
    metrics = {}
    for key in ["rouge1", "rouge2", "rougeL", "bleu"]:
        metrics[key] = float(results.get(f"eval_{key}", results.get(key, 0.0)))
    return metrics


def generate_prediction_bundle(
    trainer: Seq2SeqTrainer,
    dataset: Dataset,
    raw_records: List[Dict[str, str]],
    tokenizer: AutoTokenizer,
) -> List[Dict[str, str]]:
    outputs = trainer.predict(dataset)
    decoded_preds = decode_predictions(tokenizer, outputs.predictions)
    bundle = []
    for index, record in enumerate(raw_records):
        bundle.append(
            {
                "input": record["input"],
                "expected": record["target"],
                "prediction": decoded_preds[index].strip(),
            }
        )
    return bundle


def save_charts(
    chart_path: str,
    baseline: Dict[str, float],
    finetuned: Dict[str, float],
    improvements_pct: Dict[str, float],
    trainer: Seq2SeqTrainer,
) -> None:
    metrics = ["rouge1", "rouge2", "rougeL", "bleu"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("CodeT5+ 220M Fine-Tuning Results", fontsize=14, fontweight="bold")

    x = np.arange(len(metrics))
    width = 0.35

    base_vals = [baseline[k] for k in metrics]
    fine_vals = [finetuned[k] for k in metrics]

    axes[0].bar(x - width / 2, base_vals, width, label="Baseline", color="#4C72B0")
    axes[0].bar(x + width / 2, fine_vals, width, label="Fine-tuned", color="#55A868")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([m.upper() for m in metrics])
    axes[0].set_ylim(0, 1.0)
    axes[0].set_title("Baseline vs Fine-tuned")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend()

    pct_vals = [improvements_pct[k] for k in metrics]
    axes[1].bar(
        [m.upper() for m in metrics],
        pct_vals,
        color=["#2ecc71" if value >= 0 else "#e74c3c" for value in pct_vals],
    )
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_title("Percentage Improvement")
    axes[1].set_ylabel("%")
    axes[1].grid(axis="y", alpha=0.3)

    eval_history = [log for log in trainer.state.log_history if "eval_rougeL" in log]
    if eval_history:
        epochs = [log["epoch"] for log in eval_history]
        axes[2].plot(epochs, [log["eval_rouge1"] for log in eval_history], marker="o", label="ROUGE-1")
        axes[2].plot(epochs, [log["eval_rougeL"] for log in eval_history], marker="s", label="ROUGE-L")
        axes[2].plot(epochs, [log["eval_bleu"] for log in eval_history], marker="^", label="BLEU")
        axes[2].set_title("Validation Metrics During Training")
        axes[2].set_xlabel("Epoch")
        axes[2].grid(alpha=0.3)
        axes[2].legend()
    else:
        axes[2].text(0.5, 0.5, "No eval history found", ha="center", va="center")
        axes[2].set_axis_off()

    fig.tight_layout()
    fig.savefig(chart_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_markdown_report(
    report_path: str,
    config: Config,
    dataset_summary: Dict[str, float],
    split_sizes: Dict[str, int],
    baseline: Dict[str, float],
    finetuned: Dict[str, float],
    improvements: Dict[str, float],
    improvements_pct: Dict[str, float],
    runtime_minutes: float,
    samples: List[Dict[str, str]],
) -> None:
    lines = [
        "# CodeT5+ Fine-Tuning Report",
        "",
        "## Experiment Setup",
        f"- Base model: `{config.model_name}`",
        f"- Total valid samples: {int(dataset_summary['total_samples'])}",
        f"- Train / validation / test split: {split_sizes['train']} / {split_sizes['val']} / {split_sizes['test']}",
        f"- Max input length: {config.max_input}",
        f"- Max target length: {config.max_target}",
        f"- Batch size: {config.batch_size}",
        f"- Epochs: {config.epochs}",
        f"- Learning rate: {config.learning_rate}",
        f"- Training runtime: {runtime_minutes:.2f} minutes",
        "",
        "## Dataset Summary",
        f"- Average input length: {dataset_summary['avg_input_chars']:.2f} characters",
        f"- Median input length: {dataset_summary['median_input_chars']:.0f} characters",
        f"- Average target length: {dataset_summary['avg_target_chars']:.2f} characters",
        f"- Median target length: {dataset_summary['median_target_chars']:.0f} characters",
        f"- Maximum input length: {dataset_summary['max_input_chars']} characters",
        f"- Maximum target length: {dataset_summary['max_target_chars']} characters",
        "",
        "## Evaluation Metrics",
        "| Metric | Baseline | Fine-tuned | Improvement | Improvement % |",
        "|---|---:|---:|---:|---:|",
    ]

    for key in ["rouge1", "rouge2", "rougeL", "bleu"]:
        lines.append(
            f"| {key.upper()} | {baseline[key]:.4f} | {finetuned[key]:.4f} | {improvements[key]:.4f} | {improvements_pct[key]:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## Sample Predictions",
        ]
    )

    for idx, sample in enumerate(samples[:5], start=1):
        lines.extend(
            [
                f"### Example {idx}",
                "**Expected review comment**",
                "",
                sample["expected"],
                "",
                "**Model prediction**",
                "",
                sample["prediction"],
                "",
            ]
        )

    with open(report_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main() -> None:
    set_seed(CFG.seed)
    os.makedirs(CFG.output_dir, exist_ok=True)

    if not os.path.exists(CFG.data_file):
        raise FileNotFoundError(
            f"Training file not found: {CFG.data_file}\n"
            "Upload `training_data.jsonl` to Google Drive and update CFG.data_file."
        )

    print("Loading dataset...")
    raw_data, skipped = load_jsonl_records(CFG.data_file)
    dataset_summary = summarize_dataset(raw_data)
    print(f"Valid samples : {len(raw_data)}")
    print(f"Skipped lines : {skipped}")

    print("Splitting dataset...")
    train_data, val_data, test_data = build_datasets(raw_data)
    split_sizes = {"train": len(train_data), "val": len(val_data), "test": len(test_data)}
    print(split_sizes)

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        CFG.model_name,
        use_fast=False,
        legacy=False,
    )

    print("Tokenizing datasets...")
    train_tok = tokenize_dataset(tokenizer, train_data, CFG.max_input, CFG.max_target)
    val_tok = tokenize_dataset(tokenizer, val_data, CFG.max_input, CFG.max_target)
    test_tok = tokenize_dataset(tokenizer, test_data, CFG.max_input, CFG.max_target)

    compute_metrics = compute_metrics_builder(tokenizer)

    print("Running baseline evaluation...")
    baseline_model = AutoModelForSeq2SeqLM.from_pretrained(CFG.model_name)
    baseline_model.config.pad_token_id = tokenizer.pad_token_id

    baseline_eval_size = min(CFG.baseline_eval_size, len(test_tok))
    small_test_tok = test_tok.select(range(baseline_eval_size))
    small_test_data = test_data[:baseline_eval_size]

    baseline_args = Seq2SeqTrainingArguments(
        output_dir="/content/baseline_tmp",
        per_device_eval_batch_size=8,
        predict_with_generate=True,
        generation_max_length=CFG.max_target,
        fp16=torch.cuda.is_available(),
        report_to="none",
        dataloader_pin_memory=False,
    )

    baseline_trainer = Seq2SeqTrainer(
        model=baseline_model,
        args=baseline_args,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=baseline_model, padding="longest"),
        compute_metrics=compute_metrics,
    )

    baseline_results = baseline_trainer.evaluate(small_test_tok)
    baseline_predictions = generate_prediction_bundle(
        baseline_trainer,
        small_test_tok,
        small_test_data,
        tokenizer,
    )

    del baseline_model
    del baseline_trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("Fine-tuning model...")
    model = AutoModelForSeq2SeqLM.from_pretrained(CFG.model_name)
    model.config.pad_token_id = tokenizer.pad_token_id

    training_args = Seq2SeqTrainingArguments(
        output_dir=CFG.output_dir,
        num_train_epochs=CFG.epochs,
        per_device_train_batch_size=CFG.batch_size,
        per_device_eval_batch_size=CFG.batch_size,
        learning_rate=CFG.learning_rate,
        warmup_ratio=0.05,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        predict_with_generate=True,
        generation_max_length=CFG.max_target,
        evaluation_strategy="steps",
        eval_steps=500,
        save_strategy="steps",
        save_steps=500,
        load_best_model_at_end=True,
        metric_for_best_model="rougeL",
        greater_is_better=True,
        fp16=torch.cuda.is_available(),
        logging_steps=100,
        report_to="none",
        dataloader_pin_memory=False,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_tok,
        eval_dataset=val_tok,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model, padding=True),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    train_output = trainer.train()
    print("Evaluating fine-tuned model...")
    finetuned_results = trainer.evaluate(test_tok)
    finetuned_predictions = generate_prediction_bundle(trainer, test_tok, test_data, tokenizer)

    baseline_clean = clean_metric_dict(baseline_results)
    finetuned_clean = clean_metric_dict(finetuned_results)
    improvement = {
        key: round(finetuned_clean[key] - baseline_clean[key], 4)
        for key in baseline_clean
    }
    improvement_pct = {
        key: round((improvement[key] / baseline_clean[key]) * 100, 2) if baseline_clean[key] else 0.0
        for key in baseline_clean
    }

    metrics_df = pd.DataFrame(
        {
            "Metric": [m.upper() for m in baseline_clean.keys()],
            "Baseline": [baseline_clean[m] for m in baseline_clean.keys()],
            "Fine-tuned": [finetuned_clean[m] for m in finetuned_clean.keys()],
            "Improvement": [improvement[m] for m in improvement.keys()],
            "Improvement %": [improvement_pct[m] for m in improvement_pct.keys()],
        }
    )

    chart_path = os.path.join(CFG.output_dir, "accuracy_charts.png")
    metrics_csv_path = os.path.join(CFG.output_dir, "metrics_comparison.csv")
    metrics_json_path = os.path.join(CFG.output_dir, "metrics_report.json")
    report_md_path = os.path.join(CFG.output_dir, "research_report_summary.md")
    predictions_json_path = os.path.join(CFG.output_dir, "sample_predictions.json")
    report_pkl_path = os.path.join(CFG.output_dir, "accuracy_report.pkl")

    trainer.save_model(CFG.output_dir)
    tokenizer.save_pretrained(CFG.output_dir)

    save_charts(chart_path, baseline_clean, finetuned_clean, improvement_pct, trainer)
    metrics_df.to_csv(metrics_csv_path, index=False)

    report_payload = {
        "config": asdict(CFG),
        "dataset_summary": dataset_summary,
        "skipped_samples": skipped,
        "split_sizes": split_sizes,
        "baseline_scores": baseline_clean,
        "finetuned_scores": finetuned_clean,
        "improvement": improvement,
        "pct_improvement": improvement_pct,
        "baseline_predictions": baseline_predictions[:20],
        "finetuned_predictions": finetuned_predictions[:20],
        "train_runtime_minutes": train_output.metrics["train_runtime"] / 60.0,
        "log_history": trainer.state.log_history,
    }

    with open(metrics_json_path, "w", encoding="utf-8") as handle:
        json.dump(report_payload, handle, indent=2)

    with open(report_pkl_path, "wb") as handle:
        pickle.dump(report_payload, handle)

    with open(predictions_json_path, "w", encoding="utf-8") as handle:
        json.dump(finetuned_predictions[:20], handle, indent=2)

    write_markdown_report(
        report_md_path,
        CFG,
        dataset_summary,
        split_sizes,
        baseline_clean,
        finetuned_clean,
        improvement,
        improvement_pct,
        train_output.metrics["train_runtime"] / 60.0,
        finetuned_predictions[:5],
    )

    print("\nExperiment complete.")
    print(f"Results folder : {CFG.output_dir}")
    print(f"Metrics table  : {metrics_csv_path}")
    print(f"Charts         : {chart_path}")
    print(f"Report summary : {report_md_path}")


if __name__ == "__main__":
    main()
