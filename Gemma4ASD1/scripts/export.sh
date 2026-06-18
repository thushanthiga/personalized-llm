#!/bin/bash

# Exit on error
set -e

echo "--- Exporting Gemma 4 to Ollama ---"

# 1. Convert to GGUF
# We assume llama.cpp is in the root directory
CONVERT_SCRIPT="../../llama.cpp/convert_hf_to_gguf.py"
MODEL_DIR="./models/merged"
OUT_GGUF="./models/gemma-4-ASD1.gguf"

if [ ! -f "$CONVERT_SCRIPT" ]; then
    echo "Error: llama.cpp conversion script not found at $CONVERT_SCRIPT"
    exit 1
fi

echo "Converting merged model to GGUF..."
python3 "$CONVERT_SCRIPT" "$MODEL_DIR" --outfile "$OUT_GGUF" --outtype q4_k_m

# 2. Create Ollama Model
echo "Registering model with Ollama..."
ollama create Gemma4-ASD1 -f Modelfile

echo "--- Done! Model Gemma4-ASD1 is ready ---"
ollama list | grep Gemma4-ASD1
