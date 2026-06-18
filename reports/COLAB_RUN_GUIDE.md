# Colab Run Guide

## What to upload to Google Drive

Put these files in Google Drive before running:

- `training_data.jsonl`
- `scripts/colab_codet5_code_review_experiment.py`

Recommended Drive location for the dataset:

- `/MyDrive/training_data.jsonl`

## How to run in Google Colab

1. Open a new Colab notebook.
2. Change runtime to `GPU`.
3. Mount Drive:

```python
from google.colab import drive
drive.mount("/content/drive")
```

4. Run the experiment:

```python
%cd /content/drive/MyDrive
!python colab_codet5_code_review_experiment.py
```

If you keep the script in a folder, update the path accordingly.

## Files produced for your research report

The script saves everything to:

- `/content/drive/MyDrive/codet5p_code_review_results`

Important output files:

- `research_report_summary.md`
- `metrics_comparison.csv`
- `metrics_report.json`
- `accuracy_charts.png`
- `sample_predictions.json`
- `accuracy_report.pkl`

## What to write in the report

Use these items directly:

- Base model: `Salesforce/codet5p-220m`
- Task: code review comment generation from code diffs
- Dataset split: 80% train, 10% validation, 10% test
- Metrics: ROUGE-1, ROUGE-2, ROUGE-L, BLEU
- Training setup: batch size 8, learning rate `5e-5`, 10 epochs, early stopping
- Comparison: baseline pretrained model vs fine-tuned model
- Qualitative evidence: 3 to 5 examples from `sample_predictions.json`

## Suggested report sections

1. Dataset description
2. Pretrained model selection
3. Fine-tuning configuration
4. Evaluation metrics
5. Quantitative results table
6. Sample generated review comments
7. Discussion of improvements and limitations
