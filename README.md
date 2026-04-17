# RAG·SLM — Local AI Chatbot with Knowledge Distillation

A complete end-to-end system for running a **Retrieval-Augmented Generation (RAG)** chatbot
using locally hosted Small Language Models (SLMs) via Ollama — with optional knowledge
distillation from heavy teacher LLMs (GPT-4, Claude, etc.).

---

## Architecture

```
Your Dataset (PDF/CSV/JSON/TXT/URLs)
        │
        ▼
  [Teacher LLM]  ←── GPT-4 / Claude / Ollama:70b
        │  generates synthetic Q&A pairs
        ▼
  Fine-tune SLM (LoRA)  ←── Llama 3 / Phi / Mistral
        │
        ▼
  Ollama (local serve) ←── runs on your CPU/GPU
        │ 
        │          ┌── Vector DB (ChromaDB)
  RAG Pipeline ────┤     └── nomic-embed-text (local embeddings)
        │          └── Top-k retrieval
        ▼
  Chat UI (browser)  ←── streaming, source citations
```

---

## Quick Start

### 1. Install Ollama
```bash
# macOS / Linux
curl -fsSL https://ollama.com/install.sh | sh

# Pull a model (choose one)
ollama pull llama3.2          # 2GB, fast on CPU
ollama pull phi3.5            # 2.2GB, great quality
ollama pull mistral           # 4.1GB, very capable
ollama pull nomic-embed-text  # embeddings model (required for RAG)
```

### 2. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 3. Start the backend
```bash
cd backend
uvicorn server:app --reload --port 8000
```

### 4. Open the UI
Open `frontend/index.html` in your browser (or serve it):
```bash
python -m http.server 3000 --directory frontend
# then open http://localhost:3000
```

---

## Using the Chat UI

1. **Select a model** from the top bar dropdown
2. **Add documents** in the sidebar:
   - Drop PDF/CSV/JSON/TXT files
   - Paste a URL to scrape
   - Type/paste raw text
3. **Select a collection** (organizes your docs)
4. **Chat** — responses are grounded in your documents, with source citations

---

## Knowledge Distillation (Optional Fine-tuning)

### Step 1: Generate synthetic Q&A from your data

```bash
# Using a local Ollama model as teacher (free, no API key needed)
python scripts/distill.py \
  --input data/raw/your_docs.pdf \
  --teacher ollama:llama3.1:70b \
  --pairs 200 \
  --output data/processed/finetune_data.jsonl

# Using GPT-4 as teacher (higher quality, costs API credits)
OPENAI_API_KEY=sk-... python scripts/distill.py \
  --input data/raw/your_docs.pdf \
  --teacher gpt-4o \
  --pairs 500

# Using Claude as teacher
ANTHROPIC_API_KEY=sk-ant-... python scripts/distill.py \
  --input data/raw/your_docs.pdf \
  --teacher claude-3-5-sonnet-20241022 \
  --pairs 500
```

### Step 2: Fine-tune with LoRA

```bash
# Install fine-tuning deps first
pip install torch transformers peft trl datasets accelerate bitsandbytes

# Fine-tune (QLoRA — works on consumer GPU with 8GB VRAM)
python scripts/finetune.py \
  --data data/processed/finetune_data.jsonl \
  --model microsoft/Phi-3.5-mini-instruct \
  --output models/finetuned \
  --epochs 3

# Other supported base models:
# --model meta-llama/Llama-3.2-1B-Instruct   (smallest, fastest)
# --model mistralai/Mistral-7B-Instruct-v0.3  (most capable, needs 16GB)
# --model Qwen/Qwen2.5-1.5B-Instruct          (multilingual)
```

### Step 3: Merge LoRA + convert to GGUF

```bash
# Merge adapter into base model
python scripts/merge_lora.py \
  --base microsoft/Phi-3.5-mini-instruct \
  --adapter models/finetuned \
  --output models/merged

# Convert to GGUF (requires llama.cpp)
git clone https://github.com/ggerganov/llama.cpp
pip install -r llama.cpp/requirements.txt
python llama.cpp/convert_hf_to_gguf.py models/merged \
  --outtype q4_k_m \
  --outfile models/my-model.gguf
```

### Step 4: Load in Ollama

```bash
# Edit Modelfile.template to point to your GGUF
cp Modelfile.template Modelfile
# Edit: FROM ./models/my-model.gguf

ollama create my-rag-model -f Modelfile
ollama run my-rag-model   # test it
```

Now select `my-rag-model` in the chat UI!

---

## API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/api/models` | GET | List available Ollama models |
| `/api/collections` | GET | List document collections |
| `/api/ingest/file` | POST | Upload a file (PDF/CSV/JSON/TXT) |
| `/api/ingest/url` | POST | Scrape and ingest a URL |
| `/api/ingest/text` | POST | Ingest raw text |
| `/api/chat` | POST | Streaming RAG chat |
| `/api/collection/{name}` | DELETE | Delete a collection |
| `/api/health` | GET | Health check |

---

## Project Structure

```
rag-slm/
├── backend/
│   ├── server.py       ← FastAPI server (main entry point)
│   ├── ingest.py       ← Document parsing & chunking
│   └── retriever.py    ← ChromaDB vector store + embeddings
├── frontend/
│   └── index.html      ← Full chat UI (single file, no build needed)
├── scripts/
│   ├── distill.py      ← Knowledge distillation from teacher LLM
│   ├── finetune.py     ← LoRA/QLoRA fine-tuning
│   └── merge_lora.py   ← Merge adapter + prep for GGUF
├── data/
│   ├── raw/            ← Your source documents
│   └── processed/      ← Generated Q&A pairs (JSONL)
├── models/             ← Fine-tuned model output
├── Modelfile.template  ← Ollama Modelfile template
└── requirements.txt
```

---

## Configuration

| Env Variable | Default | Description |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama API URL |
| `CHROMA_PATH` | `./data/chromadb` | ChromaDB storage path |
| `EMBED_MODEL` | `nomic-embed-text` | Ollama embedding model |

---

## Tips

- **No GPU?** Use `llama3.2:1b` or `phi3.5` — they run well on CPU
- **Best quality?** Use `mistral` or `llama3.1:8b` with a GPU
- **Embeddings offline?** Install `sentence-transformers` as fallback (auto-detected)
- **Large PDFs?** Adjust `CHUNK_SIZE` in `ingest.py` (default: 500 chars)
- **Better retrieval?** Increase top-k in the UI sidebar slider
