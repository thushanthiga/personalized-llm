import json
import pandas as pd
from datasets import Dataset, DatasetDict
import os

def prepare_data(input_path, output_dir):
    print(f"Loading data from {input_path}...")
    
    data = []
    with open(input_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))
    
    df = pd.DataFrame(data)
    
    # Split into train and test (90/10)
    train_df = df.sample(frac=0.9, random_state=42)
    test_df = df.drop(train_df.index)
    
    train_dataset = Dataset.from_pandas(train_df)
    test_dataset = Dataset.from_pandas(test_df)
    
    dataset_dict = DatasetDict({
        'train': train_dataset,
        'test': test_dataset
    })

    
    os.makedirs(output_dir, exist_ok=True)
    dataset_dict.save_to_disk(output_dir)
    print(f"Dataset created with {len(train_df)} training and {len(test_df)} testing samples.")
    print(f"Saved to {output_dir}")

    # Also save for MLX
    mlx_dir = "mlx_data"
    os.makedirs(mlx_dir, exist_ok=True)
    train_df[['text']].to_json(os.path.join(mlx_dir, "train.jsonl"), orient='records', lines=True)
    test_df[['text']].to_json(os.path.join(mlx_dir, "valid.jsonl"), orient='records', lines=True)
    print(f"MLX data saved to {mlx_dir}")

if __name__ == "__main__":
    # Point to the file in the processed_dataset folder
    input_path = "processed_dataset/training_data.jsonl"
    output_path = "./processed_dataset_split"
    
    prepare_data(input_path, output_path)
