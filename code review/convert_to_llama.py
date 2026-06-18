import json

def convert_for_llama_cpp(input_path, output_path):
    with open(input_path, 'r', encoding='utf-8') as f_in, open(output_path, 'w', encoding='utf-8') as f_out:
        for line in f_in:
            obj = json.loads(line)
            text = obj.get("text", "")
            # We add the text and a separator
            f_out.write(text + "\n\n")

if __name__ == "__main__":
    convert_for_llama_cpp("processed_dataset/training_data.jsonl", "train_llama.txt")
    print("Converted to train_llama.txt")
