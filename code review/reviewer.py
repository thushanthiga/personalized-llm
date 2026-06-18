import os
import subprocess
import requests
import json
import argparse

def get_repo_diff(repo_url):
    repo_name = repo_url.split("/")[-1].replace(".git", "")
    temp_dir = f"temp_repos/{repo_name}"
    
    if not os.path.exists("temp_repos"):
        os.makedirs("temp_repos")
        
    if os.path.exists(temp_dir):
        print(f"Updating local repo: {repo_name}...")
        subprocess.run(["git", "-C", temp_dir, "pull"], capture_output=True)
    else:
        print(f"Cloning repo: {repo_url}...")
        subprocess.run(["git", "clone", repo_url, temp_dir], capture_output=True)
    
    # Get the diff of the last commit
    diff = subprocess.run(["git", "-C", temp_dir, "show", "HEAD"], capture_output=True, text=True).stdout
    return diff

def review_code_with_ollama(diff, model="gemma3:1b"):
    print(f"Reviewing changes with local Ollama model ({model})...")
    
    prompt = f"""### Instruction:
You are an expert code reviewer. Review the following code diff and provide a clear, specific, and constructive inline review comment.
Return ONLY the review message.

### Code diff:
{diff}

### Review comment:"""

    url = "http://localhost:11434/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False
    }
    
    try:
        response = requests.post(url, json=payload)
        response.raise_for_status()
        return response.json().get("response", "No review generated.")
    except Exception as e:
        return f"Error connecting to Ollama: {e}"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Review a GitHub repository using local Ollama model.")
    parser.add_argument("repo_url", help="The URL of the GitHub repository to review.")
    parser.add_argument("--model", default="gemma3:1b", help="The Ollama model to use.")
    
    args = parser.parse_args()
    
    diff = get_repo_diff(args.repo_url)
    if not diff:
        print("Could not retrieve diff from the repository.")
    else:
        review = review_code_with_ollama(diff, args.model)
        print("\n--- CODE REVIEW RESULT ---")
        print(review)
        print("--------------------------")
