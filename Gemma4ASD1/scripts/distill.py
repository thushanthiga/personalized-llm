import argparse
import json
import os
import time
import httpx
from pathlib import Path

# Teacher model settings
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

def call_teacher(prompt: str, model: str) -> str:
    """Calls the teacher model via Ollama API."""
    try:
        response = httpx.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False},
            timeout=120,
        )
        response.raise_for_status()
        return response.json()["response"].strip()
    except Exception as e:
        print(f"Error calling teacher model: {e}")
        return ""

def generate_dataset(input_file: str, output_file: str, teacher: str, num_pairs: int):
    print(f"Reading {input_file}...")
    with open(input_file, "r") as f:
        content = f.read()

    # Simple chunking by paragraph or section
    chunks = [c.strip() for c in content.split("\n\n") if len(c.strip()) > 50]
    if not chunks:
        chunks = [content] # Use whole file if no paragraphs

    print(f"Loaded {len(chunks)} chunks.")
    
    questions_per_chunk = max(1, num_pairs // len(chunks))
    dataset = []

    for i, chunk in enumerate(chunks):
        if len(dataset) >= num_pairs:
            break
            
        print(f"Processing chunk {i+1}/{len(chunks)}...")
        
        # 1. Generate questions
        q_prompt = f"""Given the following context about a person's portfolio, generate {questions_per_chunk} diverse questions that someone might ask about their skills, experience, or projects.
Return ONLY a JSON list of strings.

Context:
{chunk}
"""
        q_response = call_teacher(q_prompt, teacher)
        try:
            # Try to find JSON list in response
            start = q_response.find("[")
            end = q_response.rfind("]") + 1
            if start == -1 or end == 0:
                print(f"  Warning: No JSON list found in teacher response for chunk {i+1}")
                continue
                
            questions = json.loads(q_response[start:end])
            
            if not isinstance(questions, list):
                print(f"  Warning: Teacher response is not a list for chunk {i+1}")
                continue

            for question in questions:
                if not isinstance(question, str):
                    continue
                    
                # 2. Generate answer
                a_prompt = f"""Answer the following question accurately based on the provided portfolio context. 
Be professional and conversational.

Context:
{chunk}

Question:
{question}

Answer:"""
                answer = call_teacher(a_prompt, teacher)
                
                if answer:
                    item = {
                        "instruction": question,
                        "input": "",
                        "output": answer
                    }
                    dataset.append(item)
                    # Safe slicing
                    display_q = str(question)[:50]
                    print(f"  Generated pair: {display_q}...")
                    
                    # Save progressively
                    with open(output_file, "a") as f:
                        f.write(json.dumps(item) + "\n")
                
                if len(dataset) >= num_pairs:
                    break
                    
        except Exception as e:
            print(f"  Error parsing teacher response: {e}")

    print(f"Done! Generated {len(dataset)} pairs in {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/portfolio.md")
    parser.add_argument("--output", default="processed/finetune.jsonl")
    parser.add_argument("--teacher", default="phi3.5", help="Ollama model to use as teacher")
    parser.add_argument("--pairs", type=int, default=50)
    args = parser.parse_args()
    
    # Clear output file if exists
    if os.path.exists(args.output):
        os.remove(args.output)
        
    generate_dataset(args.input, args.output, args.teacher, args.pairs)
