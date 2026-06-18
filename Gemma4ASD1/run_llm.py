import httpx
import json
import argparse
import sys

OLLAMA_URL = "http://localhost:11434/api/generate"

def ask_gemma(prompt, model="Gemma4-Personal"):
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False
    }
    
    try:
        response = httpx.post(OLLAMA_URL, json=payload, timeout=60.0)
        response.raise_for_status()
        result = response.json()
        return result.get("response", "No response received.")
    except Exception as e:
        return f"Error connecting to Ollama: {e}"

def main():
    parser = argparse.ArgumentParser(description="Run prompts against your personal Gemma 4 model.")
    parser.add_argument("prompt", nargs="?", help="The prompt to send to the model.")
    parser.add_argument("--model", default="Gemma4-Personal", help="Ollama model name.")
    args = parser.parse_args()

    if not args.prompt:
        print("Welcome to your Personalized Gemma 4 Assistant!")
        print("Type your prompt below (or 'exit' to quit):")
        while True:
            try:
                user_input = input("\nUser > ")
                if user_input.lower() in ['exit', 'quit']:
                    break
                
                print("Gemma > ", end="", flush=True)
                response = ask_gemma(user_input, args.model)
                print(response)
            except KeyboardInterrupt:
                break
    else:
        response = ask_gemma(args.prompt, args.model)
        print(response)

if __name__ == "__main__":
    main()
