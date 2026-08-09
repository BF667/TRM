"""
Custom Dataset Example - Training with Your Own Data

This example shows how to train TRM with different data formats:
- JSONL (JSON Lines)
- Plain text files
- CSV files
- JSON arrays
- HuggingFace datasets

Usage:
    python examples/02_custom_dataset.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from trm import Trainer, DatasetLoader
from trm.config import ModelConfig, TrainingConfig, DataConfig


def create_example_datasets():
    """Create example datasets in various formats."""
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    # 1. JSONL format (recommended)
    jsonl_path = data_dir / "train.jsonl"
    if not jsonl_path.exists():
        texts = [
            "The sun rises in the east and sets in the west.",
            "Python is a versatile programming language.",
            "Artificial intelligence is transforming industries.",
            "Climate change is a global challenge requiring action.",
            "Space exploration continues to push boundaries.",
            "Music has the power to evoke emotions and memories.",
            "Healthy eating habits contribute to overall well-being.",
            "Technology connects people across the globe.",
            "Education is the foundation of personal growth.",
            "Nature provides beauty and inspiration to all.",
        ]
        with open(jsonl_path, 'w') as f:
            for text in texts:
                f.write(f'{{"text": "{text}"}}\n')
        print(f"Created: {jsonl_path}")
    
    # 2. Plain text format
    txt_path = data_dir / "train.txt"
    if not txt_path.exists():
        content = """The ocean covers more than 70% of Earth's surface.
Mountains reach towards the sky with majestic peaks.
Rivers flow through valleys bringing life wherever they go.
Forests are home to countless species of plants and animals.
Deserts stretch across landscapes with their golden sands.
Cities pulse with energy and human activity.
Stars twinkle in the night sky above us.
Wind carries seeds across fields and meadows."""
        with open(txt_path, 'w') as f:
            f.write(content)
        print(f"Created: {txt_path}")
    
    # 3. CSV format
    csv_path = data_dir / "train.csv"
    if not csv_path.exists():
        import csv
        rows = [
            {"content": "Innovation drives progress in every field."},
            {"content": "Collaboration leads to better solutions."},
            {"content": "Curiosity fuels scientific discovery."},
            {"content": "Perseverance overcomes many obstacles."},
            {"content": "Creativity transforms ordinary into extraordinary."},
        ]
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=["content"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"Created: {csv_path}")
    
    # 4. JSON format
    json_path = data_dir / "train.json"
    if not json_path.exists():
        import json
        data = {
            "data": [
                {"sentence": "Books open doors to new worlds."},
                {"sentence": "Learning never truly ends."},
                {"sentence": "Kindness costs nothing but means everything."},
                {"sentence": "Adventure awaits those who seek it."},
                {"sentence": "Dreams can become reality with effort."},
            ]
        }
        with open(json_path, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"Created: {json_path}")


def demonstrate_data_loading():
    """Demonstrate loading different data formats."""
    print("\n" + "=" * 60)
    print("Data Loading Demonstration")
    print("=" * 60 + "\n")
    
    formats_to_demo = [
        ("jsonl", "data/train.jsonl", "text"),
        ("txt", "data/train.txt", None),
        ("csv", "data/train.csv", "content"),
        ("json", "data/train.json", "sentence"),
    ]
    
    for format_type, path, text_field in formats_to_demo:
        if not Path(path).exists():
            continue
            
        print(f"\n--- Loading {format_type.upper()} from {path} ---")
        
        loader = DatasetLoader(
            format=format_type,
            text_field=text_field or "text",
        )
        
        samples = loader.load(path)
        print(f"  Loaded: {len(samples)} samples")
        
        if samples:
            print(f"  First sample: '{samples[0].text[:80]}...'")


def main():
    """Run custom dataset example."""
    print("\n" + "=" * 60)
    print("TRM Custom Dataset Example")
    print("=" * 60 + "\n")
    
    # Step 1: Create example datasets
    print("Step 1: Creating example datasets...")
    create_example_datasets()
    
    # Step 2: Demonstrate data loading
    print("\nStep 2: Demonstrating data loading capabilities...")
    demonstrate_data_loading()
    
    # Step 3: Train with JSONL dataset
    print("\n" + "-" * 60)
    print("Step 3: Training with JSONL dataset...")
    print("-" * 60)
    
    config = TRMConfig(
        model=ModelConfig.from_preset("mini"),  # Use mini for fast demo
        training=TrainingConfig(
            epochs=2,
            batch_size=4,
            learning_rate=5e-5,
            output_dir="./output/custom_dataset",
            logging_steps=10,
        ),
        data=DataConfig(
            dataset_path="data/train.jsonl",
            dataset_format="jsonl",
            text_field="text",
            max_seq_length=64,
            validation_split=0.2,
        ),
    )
    
    trainer = Trainer(config=config)
    results = trainer.train()
    
    # Step 4: Show how to use custom text field
    print("\n" + "-" * 60)
    print("Step 4: Using custom text field (CSV example)...")
    print("-" * 60)
    
    csv_config = DataConfig(
        dataset_path="data/train.csv",
        dataset_format="csv",
        text_field="content",  # Custom field name!
        max_seq_length=64,
    )
    
    loader = DatasetLoader(format="csv", text_field="content")
    samples = loader.load("data/train.csv")
    print(f"Loaded {len(samples)} samples from CSV using 'content' field")
    
    # Summary
    print("\n" + "=" * 60)
    print("Custom Dataset Example Complete! ✓")
    print("=" * 60)
    print("\nSupported formats:")
    print("  • JSONL - Recommended for large datasets")
    print("  • TXT  - Simple line-by-line text")
    print("  • CSV  - With customizable column name")
    print("  • JSON - Array or {'data': [...]} format")
    print("  • HF   - HuggingFace Hub datasets")
    print("\nTips:")
    print("  • Use --text-field to specify your text column")
    print("  • JSONL is fastest for large-scale training")
    print("  • Split validation with --validation-split\n")


# Import at end to avoid circular dependency issues
from trm.config import TRMConfig


if __name__ == "__main__":
    main()
