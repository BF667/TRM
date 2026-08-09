"""
HuggingFace Dataset Example - Load & Train with HF Datasets

This example demonstrates how to load and train on HuggingFace Hub datasets,
including those with configs/subsets like fineweb-edu.

Usage:
    python examples/04_hf_dataset.py
    
Examples of supported datasets:
    - HuggingFaceFW/fineweb-edu (with CC-MAIN-YYYY-MM configs)
    - wikitext (with wikitext-2-raw-v1, wikitext-103-raw-v1 configs)
    - imdb, squad, glue benchmarks
    - Any dataset from HuggingFace Hub!
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from trm import (
    EasyTrainer,
    Trainer,
    load_hf_dataset,
    get_hf_dataset_configs,
    list_available_columns,
    DatasetLoader,
)
from trm.config import ModelConfig, TrainingConfig, DataConfig, TRMConfig


def example_1_simple_load():
    """
    Example 1: Simple HuggingFace dataset loading
    Like: from datasets import load_dataset
          ds = load_dataset("HuggingFaceFW/fineweb-edu", "CC-MAIN-2013-20")
    """
    print("\n" + "=" * 60)
    print("Example 1: Simple HF Dataset Loading")
    print("=" * 60 + "\n")
    
    # Method A: Using helper function (recommended!)
    print("Method A: Using load_hf_dataset() helper")
    print("-" * 40)
    
    samples = load_hf_dataset(
        dataset_name="HuggingFaceFW/fineweb-edu",
        config="CC-MAIN-2013-20",           # The subset/config
        split="train",
        text_field="text",                   # Column containing text
        max_samples=100,                     # Limit for demo
    )
    
    print(f"\n✓ Loaded {len(samples)} samples")
    if samples:
        print(f"  First sample preview:")
        print(f"  '{samples[0].text[:200]}...'")
        if samples[0].metadata:
            print(f"  Metadata keys: {list(samples[0].metadata.keys())}")


def example_2_with_loader():
    """
    Example 2: Using DatasetLoader class directly
    More control over loading options
    """
    print("\n" + "=" * 60)
    print("Example 2: Using DatasetLoader Class")
    print("=" * 60 + "\n")
    
    # Create loader with custom settings
    loader = DatasetLoader(
        format="hf",
        text_field="text",
        hf_config="CC-MAIN-2013-20",         # Config/subset
        hf_split="train",
        streaming=False,                       # Set True for large datasets
        trust_remote_code=True,                # For custom datasets
    )
    
    # Load the dataset
    samples = loader.load(
        "HuggingFaceFW/fineweb-edu",
        max_samples=50,
    )
    
    print(f"✓ Loaded {len(samples)} samples using DatasetLoader")


def example_3_explore_dataset():
    """
    Example 3: Explore available configs and columns
    Useful when you don't know the dataset structure
    """
    print("\n" + "=" * 60)
    print("Example 3: Exploring Dataset Structure")
    print("=" * 60 + "\n")
    
    dataset_name = "HuggingFaceFW/fineweb-edu"
    
    # Get available configs
    print(f"Getting configs for '{dataset_name}'...")
    try:
        configs = get_hf_dataset_configs(dataset_name)
        print(f"\n✓ Found {len(configs)} configs:")
        
        # Show first 10 configs
        for config in configs[:10]:
            print(f"  • {config}")
        
        if len(configs) > 10:
            print(f"  ... and {len(configs) - 10} more")
            
    except Exception as e:
        print(f"Error getting configs: {e}")
        return
    
    # List columns in a specific config
    config_to_inspect = configs[0]  # Use first config
    print(f"\nInspecting columns for config: '{config_to_inspect}'...")
    
    try:
        columns = list_available_columns(dataset_name, config=config_to_inspect)
        print(f"\n✓ Available columns:")
        for col in columns:
            print(f"  • {col}")
    except Exception as e:
        print(f"Error listing columns: {e}")


def example_4_train_with_hf_dataset():
    """
    Example 4: Train a model using HuggingFace dataset
    Full pipeline from loading to training
    """
    print("\n" + "=" * 60)
    print("Example 4: Training with HF Dataset")
    print("=" * 60 + "\n")
    
    # Option A: EasyTrainer with HF dataset path
    print("Option A: Using EasyTrainer (quickest)")
    print("-" * 40)
    
    trainer = EasyTrainer(
        model_size="tiny",                    # Smallest model for fast demo
        dataset="hf:HuggingFaceFW/fineweb-edu:CC-MAIN-2013-20",  # HF format
        epochs=1,                             # Just 1 epoch for demo
        batch_size=4,
        learning_rate=1e-4,
        output_dir="./output/hf_demo",
        max_length=128,                        # Shorter sequences
    )
    
    # Note: To actually train, uncomment below:
    # results = trainer.train()
    
    print("\n✓ Trainer configured! Ready to train.")
    print("  (Uncomment results = trainer.train() to start training)")
    
    # Option B: Full configuration with DataConfig
    print("\n\nOption B: Full Configuration (more control)")
    print("-" * 40)
    
    config = TRMConfig(
        model=ModelConfig.from_preset("mini"),
        training=TrainingConfig(
            epochs=2,
            batch_size=8,
            learning_rate=5e-5,
            output_dir="./output/hf_full_demo",
            logging_steps=50,
        ),
        data=DataConfig(
            dataset_path="HuggingFaceFW/fineweb-edu",   # HF dataset name
            dataset_format="hf",                         # Format is 'hf'
            text_field="text",                           # Text column
            hf_config="CC-MAIN-2013-20",                 # Subset/config!
            max_seq_length=256,
            validation_split=0.05,                        # 5% for validation
            streaming=False,                             # Or True for large data
        ),
    )
    
    # Save config
    config.save_yaml("./configs/hf_training_config.yaml")
    print("✓ Configuration saved to ./configs/hf_training_config.yaml")
    
    # Uncomment to train:
    # trainer = Trainer(config)
    # results = trainer.train()


def example_5_streaming_large_datasets():
    """
    Example 5: Streaming mode for very large datasets
    Memory-efficient loading for datasets that don't fit in RAM
    """
    print("\n" + "=" * 60)
    print("Example 5: Streaming Mode for Large Datasets")
    print("=" * 60 + "\n")
    
    print("For large datasets (100GB+), use streaming mode:\n")
    
    # Streaming loader - loads data on-the-fly
    loader = DatasetLoader(
        format="hf",
        text_field="text",
        hf_config="CC-MAIN-2023-50",              # Recent/large config
        streaming=True,                            # Enable streaming!
        max_samples=10000,                          # Limit what we take
    )
    
    # Note: With streaming, you can process unlimited data
    # without running out of memory
    
    print("Streaming configuration:")
    print("  • Dataset: HuggingFaceFW/fineweb-edu")
    print("  • Config: CC-MAIN-2023-50 (large!)")
    print("  • Mode: streaming=True")
    print("  • Max samples: 10,000")
    print("\nBenefits of streaming:")
    print("  ✓ Uses minimal RAM regardless of dataset size")
    print("  ✓ Can process petabyte-scale datasets")
    print("  ✓ Perfect for production pipelines")
    print("\nTo enable, set streaming=True in DatasetLoader or DataConfig")


def example_6_popular_datasets():
    """
    Example 6: Quick reference for popular HuggingFace datasets
    Copy-paste ready examples!
    """
    print("\n" + "=" * 60)
    print("Example 6: Popular Datasets Quick Reference")
    print("=" * 60 + "\n")
    
    examples = {
        "FineWeb-Edu": {
            "name": "HuggingFaceFW/fineweb-edu",
            "config": "CC-MAIN-2013-20",
            "field": "text",
            "code": '''samples = load_hf_dataset(
    "HuggingFaceFW/fineweb-edu",
    config="CC-MAIN-2013-20",
    text_field="text",
    max_samples=1000
)''',
        },
        "WikiText": {
            "name": "wikitext",
            "config": "wikitext-2-raw-v1",
            "field": "text",
            "code": '''samples = load_hf_dataset(
    "wikitext",
    config="wikitext-2-raw-v1",
    text_field="text"
)''',
        },
        "IMDB Reviews": {
            "name": "imdb",
            "config": None,  # No config needed
            "field": "text",
            "code": '''samples = load_hf_dataset(
    "imdb",
    text_field="text"
)''',
        },
        "SQuAD QA": {
            "name": "squad",
            "config": None,
            "field": "context",
            "code": '''samples = load_hf_dataset(
    "squad",
    text_field="context"
)''',
        },
    }
    
    for name, info in examples.items():
        print(f"📚 {name}")
        print(f"   Dataset: {info['name']}")
        if info['config']:
            print(f"   Config: {info['config']}")
        print(f"   Text field: {info['field']}")
        print(f"   Code:")
        for line in info["code"].split("\n"):
            print(f"     {line}")
        print()


def main():
    """Run all HuggingFace dataset examples."""
    print("\n" + "#" * 60)
    print("# TRM - HuggingFace Dataset Examples")
    print("#" * 60)
    print("""
These examples show how to load and train on any HuggingFace dataset,
including complex ones with configs/subsets like fineweb-edu.

Prerequisites:
    pip install datasets  # HuggingFace datasets library
""")
    
    try:
        # Run examples
        example_1_simple_load()
        example_2_with_loader()
        example_3_explore_dataset()
        example_4_train_with_hf_dataset()
        example_5_streaming_large_datasets()
        example_6_popular_datasets()
        
        print("\n" + "=" * 60)
        print("All Examples Completed! ✓")
        print("=" * 60)
        
        print("""
Quick Start Commands:

# 1. Install dependencies
pip install datasets

# 2. Explore a dataset
python -c "
from trm import get_hf_dataset_configs, list_available_columns
configs = get_hf_dataset_configs('HuggingFaceFW/fineweb-edu')
print('Configs:', configs[:5])
cols = list_available_columns('HuggingFaceFW/fineweb-edu', configs[0])
print('Columns:', cols)
"

# 3. Train with fineweb-edu
trm train --model mini --data-format hf \\
    --data HuggingFaceFW/fineweb-edu \\
    --hf-config CC-MAIN-2013-20 \\
    --text-field text \\
    --max-samples 1000 \\
    --epochs 2

# 4. Or use Python API
from trm import load_hf_dataset, EasyTrainer
samples = load_hf_dataset("HuggingFaceFW/fineweb-edu", "CC-MAIN-2013-20")
trainer = EasyTrainer(model_size="mini", ...)
""")
        
    except ImportError as e:
        print(f"\n⚠ Missing dependency: {e}")
        print("Install with: pip install datasets")
    except Exception as e:
        print(f"\n⚠ Error: {e}")
        print("Some examples may require internet access or specific datasets.")


if __name__ == "__main__":
    main()
