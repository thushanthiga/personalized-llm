import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import argparse

def merge_adapters(base_model_name, adapter_path, output_path):
    print(f"Loading base model: {base_model_name}")
    # Load the base model
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.float16,
        device_map="cpu",  # Load on CPU for merging to avoid MPS memory limits
        low_cpu_mem_usage=True,
    )

    print(f"Loading adapter from: {adapter_path}")
    # Load the PEFT model with the adapter
    model = PeftModel.from_pretrained(base_model, adapter_path)

    print("Merging adapter with base model...")
    # Merge the adapter weights into the base model
    merged_model = model.merge_and_unload()

    print(f"Saving merged model to: {output_path}")
    # Save the merged model
    merged_model.save_pretrained(output_path, safe_serialization=True)
    
    # Save the tokenizer as well
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    tokenizer.save_pretrained(output_path)
    
    print("Merge complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="unsloth/gemma-2-2b-it")
    parser.add_argument("--adapter-path", default="models/adapter")
    parser.add_argument("--output-path", default="models/merged")
    args = parser.parse_args()
    
    merge_adapters(args.base_model, args.adapter_path, args.output_path)
