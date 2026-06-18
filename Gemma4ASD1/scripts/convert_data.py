import json
import os

def convert():
    input_file = "data/portfolio.md"
    output_file = "processed/finetune.jsonl"

    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found.")
        return

    os.makedirs("processed", exist_ok=True)

    print(f"Converting {input_file} to training format...")

    all_items = []
    with open(input_file, "r") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try:
                data = json.loads(line)
                messages = data.get("messages", [])
                user_msg = next((m["content"] for m in messages if m["role"] == "user"), "")
                assistant_msg = next((m["content"] for m in messages if m["role"] == "assistant"), "")
                
                if user_msg and assistant_msg:
                    full_text = f"<start_of_turn>user\n{user_msg}<end_of_turn>\n<start_of_turn>model\n{assistant_msg}<end_of_turn>"
                    all_items.append({"text": full_text})
            except:
                pass

    if not all_items:
        print("No valid data pairs found.")
        return

    import random
    random.seed(42)
    random.shuffle(all_items)

    train_count = int(len(all_items) * 0.8)
    valid_count = int(len(all_items) * 0.1)
    
    train_items = all_items[:train_count]
    valid_items = all_items[train_count:train_count+valid_count]
    test_items = all_items[train_count+valid_count:]

    def write_jsonl(path, items):
        with open(path, "w") as f:
            for item in items:
                f.write(json.dumps(item) + "\n")

    write_jsonl("processed/train.jsonl", train_items)
    write_jsonl("processed/valid.jsonl", valid_items)
    write_jsonl("processed/test.jsonl", test_items)

    print(f"Done! Split {len(all_items)} samples into:")
    print(f" - Train: {len(train_items)}")
    print(f" - Valid: {len(valid_items)}")
    print(f" - Test: {len(test_items)}")

if __name__ == "__main__":
    convert()
