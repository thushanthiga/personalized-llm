"""
Merge LoRA adapter into base model & convert to GGUF for Ollama.

Usage:
  python merge_lora.py --base microsoft/Phi-3.5-mini-instruct \\
                        --adapter models/finetuned \\
                        --output models/merged

Then convert to GGUF (requires llama.cpp):
  python llama.cpp/convert_hf_to_gguf.py models/merged --outtype q4_k_m --outfile models/my-model.gguf

Then create Ollama model:
  ollama create my-rag-model -f Modelfile
"""

import argparse
import os
import shutil
from pathlib import Path


def merge(base_model: str, adapter_path: str, output_dir: str):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel

    print(f"Loading base model: {base_model}")
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        device_map="cpu",
        trust_remote_code=True,
    )

    print(f"Loading LoRA adapter: {adapter_path}")
    model = PeftModel.from_pretrained(model, adapter_path)

    print("Merging adapter into base weights...")
    model = model.merge_and_unload()

    os.makedirs(output_dir, exist_ok=True)
    print(f"Saving merged model → {output_dir}")
    model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)

    print("\n✓ Merge complete!")
    print(f"\nTo convert to GGUF and use with Ollama:")
    print(f"  1. Clone llama.cpp: git clone https://github.com/ggerganov/llama.cpp")
    print(f"  2. Convert: python llama.cpp/convert_hf_to_gguf.py {output_dir} --outtype q4_k_m --outfile models/my-model.gguf")
    print(f"  3. Create Modelfile (see Modelfile.template) and run: ollama create my-model -f Modelfile")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, help="HuggingFace base model ID")
    parser.add_argument("--adapter", required=True, help="Path to LoRA adapter directory")
    parser.add_argument("--output", default="models/merged", help="Output directory for merged model")
    args = parser.parse_args()
    merge(args.base, args.adapter, args.output)
