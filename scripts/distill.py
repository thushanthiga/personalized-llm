"""
Knowledge Distillation Script
=============================
Uses a "teacher" LLM (GPT-4, Claude, or any Ollama model) to generate
synthetic instruction/response pairs from your raw dataset.

These pairs are then used to fine-tune the small local SLM.

Usage:
  python distill.py --input data/raw/docs.pdf --teacher gpt-5.2 --pairs 200
  python distill.py --input data/raw/qa.json  --teacher ollama:llama3.1:70b
  python distill.py --input data/raw/data.csv  --teacher claude-3-5-sonnet-20241022
"""

import argparse
import json
import os
import time
import random
from pathlib import Path

# ── Teacher LLM backends ──────────────────────────────────────────────────────

def call_openai(prompt: str, model: str) -> str:
    import openai
    client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    r = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.8,
        max_tokens=800,
    )
    return r.choices[0].message.content.strip()


def call_anthropic(prompt: str, model: str) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    r = client.messages.create(
        model=model,
        max_tokens=800,
        messages=[{"role": "user", "content": prompt}],
    )
    return r.content[0].text.strip()


def call_ollama(prompt: str, model: str) -> str:
    import httpx
    base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    r = httpx.post(
        f"{base}/api/generate",
        json={"model": model, "prompt": prompt, "stream": False},
        timeout=120,
    )
    r.raise_for_status()
    return r.json()["response"].strip()


def call_teacher(prompt: str, teacher: str) -> str:
    """Route to correct teacher backend."""
    if teacher.startswith("gpt-") or teacher.startswith("o1"):
        return call_openai(prompt, teacher)
    elif teacher.startswith("claude-"):
        return call_anthropic(prompt, teacher)
    elif teacher.startswith("ollama:"):
        model = teacher[len("ollama:"):]
        return call_ollama(prompt, model)
    else:
        # Default: try Ollama
        return call_ollama(prompt, teacher)


# ── Prompts ───────────────────────────────────────────────────────────────────

QUESTION_PROMPT = """You are creating a high-quality training dataset for a conversational AI assistant.

Given the following document excerpt, generate {n} diverse, natural-language questions that someone might ask about this content. Make them varied: some factual, some analytical, some asking for explanations, some asking for recommendations.

Document:
\"\"\"
{text}
\"\"\"

Return ONLY a JSON array of strings (the questions), no other text.
Example format: ["Question 1?", "Question 2?"]"""

ANSWER_PROMPT = """You are a helpful, knowledgeable assistant. Answer the following question based on the provided context. Be conversational, accurate, and thorough. If the context doesn't contain enough information, say so.

Context:
\"\"\"
{text}
\"\"\"

Question: {question}

Answer:"""


# ── Core distillation ─────────────────────────────────────────────────────────

def load_chunks_from_file(path: str) -> list[str]:
    """Load and chunk a file for distillation."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))
    from ingest import ingest_file

    filepath = Path(path)
    content = filepath.read_bytes()
    suffix = filepath.suffix.lower()
    chunks = ingest_file(content, suffix, filepath.name)
    return [c["text"] for c in chunks]


def generate_pairs(
    chunks: list[str],
    teacher: str,
    target_pairs: int,
    questions_per_chunk: int = 3,
    output_path: str = "data/processed/finetune_data.jsonl",
    delay: float = 0.5,
) -> list[dict]:
    """
    Generate synthetic Q&A pairs from document chunks.
    Output format: Alpaca-style instruction tuning format.
    """
    pairs = []
    os.makedirs(Path(output_path).parent, exist_ok=True)

    # Sample chunks to target total pairs
    chunks_needed = max(1, target_pairs // questions_per_chunk)
    sampled = random.sample(chunks, min(len(chunks), chunks_needed))

    print(f"Generating ~{target_pairs} Q&A pairs from {len(sampled)} chunks using {teacher}...")
    print(f"Output → {output_path}\n")

    for i, chunk in enumerate(sampled):
        if len(pairs) >= target_pairs:
            break

        print(f"[{i+1}/{len(sampled)}] Generating questions for chunk...")
        try:
            # Step 1: Generate questions
            q_prompt = QUESTION_PROMPT.format(n=questions_per_chunk, text=chunk[:1500])
            q_response = call_teacher(q_prompt, teacher)

            # Parse JSON array
            questions = json.loads(q_response.strip())
            if not isinstance(questions, list):
                continue

            # Step 2: Generate answers for each question
            for question in questions[:questions_per_chunk]:
                if len(pairs) >= target_pairs:
                    break
                print(f"  Q: {question[:80]}...")
                a_prompt = ANSWER_PROMPT.format(text=chunk[:1500], question=question)
                answer = call_teacher(a_prompt, teacher)

                pair = {
                    "instruction": question,
                    "input": "",
                    "output": answer,
                    "source_chunk": chunk[:300],
                }
                pairs.append(pair)
                print(f"  A: {answer[:80]}...\n")

                # Append to file immediately (crash-safe)
                with open(output_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(pair, ensure_ascii=False) + "\n")

                time.sleep(delay)

        except json.JSONDecodeError as e:
            print(f"  ⚠ JSON parse error: {e}, skipping chunk")
        except Exception as e:
            print(f"  ⚠ Error: {e}")
            time.sleep(2)

    print(f"\n✓ Generated {len(pairs)} Q&A pairs → {output_path}")
    return pairs


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Knowledge Distillation from documents")
    parser.add_argument("--input", required=True, help="Input file (PDF, CSV, JSON, TXT)")
    parser.add_argument("--teacher", default="ollama:llama3.1:70b",
                        help="Teacher model: gpt-5.2 | claude-3-5-sonnet-20241022 | ollama:<model>")
    parser.add_argument("--pairs", type=int, default=100, help="Target number of Q&A pairs")
    parser.add_argument("--output", default="data/processed/finetune_data.jsonl",
                        help="Output JSONL file path")
    parser.add_argument("--delay", type=float, default=0.5, help="Delay between API calls (seconds)")
    args = parser.parse_args()

    print(f"Loading {args.input}...")
    chunks = load_chunks_from_file(args.input)
    print(f"Loaded {len(chunks)} chunks.\n")

    generate_pairs(
        chunks=chunks,
        teacher=args.teacher,
        target_pairs=args.pairs,
        output_path=args.output,
        delay=args.delay,
    )
