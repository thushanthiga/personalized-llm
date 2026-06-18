import argparse
import os
import mlx_lm.lora as lora
import types

def train_mlx(model_id, data_dir, iters, batch_size, learning_rate):
    print(f"--- Starting MLX Training for {model_id} ---")
    
    # MLX-LM training arguments
    args = types.SimpleNamespace(
        model=model_id,
        data=data_dir,
        train=True,
        iters=iters,
        batch_size=batch_size,
        learning_rate=learning_rate,
        steps_per_report=10,
        steps_per_eval=50,
        val_batches=10,
        save_every=50,
        test=True,
        test_batches=10,
        max_seq_length=1024,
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
        lora_parameters=None, # Use defaults
        lora_layers=16, # Legacy compatibility
    )

    try:
        lora.run(args)
        print("\n--- Training Complete! ---")
        print("Model weights saved in 'adapters/' directory")
    except Exception as e:
        print(f"Error during training: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="mlx-community/gemma-2-2b-it-4bit")
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    args = parser.parse_args()
    
    train_mlx(args.model, "processed/", args.iters, args.batch_size, args.lr)
