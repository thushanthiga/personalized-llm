import mlx_lm.lora as lora
from mlx_lm.utils import load
import types

args = types.SimpleNamespace(
    model="mlx-community/gemma-2-2b-it-4bit",
    data="processed/",
    train=True,
    iters=10,
    batch_size=1,
    learning_rate=1e-5,
    steps_per_report=1,
    steps_per_eval=10,
    val_batches=1,
    save_every=50,
    test=False,
    test_batches=1,
    max_seq_length=512,
    config=None,
    grad_checkpoint=False,
    resume_adapter_file=None,
    adapter_path="adapters",
    seed=42,
    num_layers=16,
    report_to=None,
    project_name="gemma-lora",
    fine_tune_type="lora",
    optimizer="adamw",
    grad_accumulation_steps=1,
    mask_prompt=False,
    clear_cache_threshold=None,
)

print("Starting training via function call...")
lora.run(args)
print("Done!")
