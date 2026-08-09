"""
Quick Start Example - Train a Mini GPT Model

This is the simplest way to get started with TRM.
We'll train a tiny model on sample data to verify everything works.

Usage:
    python examples/01_quick_start.py
"""

import sys
from pathlib import Path

# Add parent directory to path for imports when running directly
sys.path.insert(0, str(Path(__file__).parent.parent))

from trm import EasyTrainer, DatasetLoader
from trm.config import DataConfig


def create_sample_data(output_path: str = "data/sample.jsonl") -> None:
    """Create sample training data if it doesn't exist."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    if path.exists():
        print(f"Sample data already exists: {output_path}")
        return
    
    # Sample texts covering various topics
    samples = [
        {"text": "The quick brown fox jumps over the lazy dog."},
        {"text": "Machine learning is a subset of artificial intelligence."},
        {"text": "Neural networks are inspired by biological neural systems."},
        {"text": "Natural language processing enables computers to understand text."},
        {"text": "Deep learning models can learn complex patterns from data."},
        {"text": "Transformers have revolutionized natural language processing."},
        {"text": "Language models predict the next word in a sequence."},
        {"text": "Training large models requires significant computational resources."},
        {"text": "Gradient descent optimizes model parameters during training."},
        {"text": "Attention mechanisms allow models to focus on relevant parts of input."},
        {"text": "The field of AI continues to advance rapidly."},
        {"text": "Python is a popular programming language for machine learning."},
        {"text": "PyTorch provides flexible tools for deep learning research."},
        {"text": "HuggingFace Transformers makes NLP accessible to everyone."},
        {"text": "Pretrained models can be fine-tuned for specific tasks."},
        {"text": "Data quality is crucial for training effective models."},
        {"text": "Regularization helps prevent overfitting in neural networks."},
        {"text": "Batch normalization stabilizes and accelerates training."},
        {"text": "Learning rate scheduling improves convergence."},
        {"text": "Transfer learning leverages knowledge from pretrained models."},
    ]
    
    with open(path, 'w') as f:
        for sample in samples:
            f.write(f'{sample}\n')
    
    print(f"Created sample data: {output_path} ({len(samples)} samples)")


def main():
    """Run quick start example."""
    print("\n" + "=" * 60)
    print("TRM Quick Start Example")
    print("=" * 60 + "\n")
    
    # Step 1: Create sample data
    print("Step 1: Creating sample data...")
    data_path = "data/sample.jsonl"
    create_sample_data(data_path)
    
    # Step 2: Verify data loads correctly
    print("\nStep 2: Verifying data loading...")
    loader = DatasetLoader(format="jsonl", text_field="text")
    samples = loader.load(data_path)
    print(f"  Loaded {len(samples)} samples successfully!")
    print(f"  Sample: '{samples[0].text}'")
    
    # Step 3: Create trainer with mini model (tiny, fast!)
    print("\nStep 3: Setting up trainer with 'mini' model...")
    trainer = EasyTrainer(
        model_size="mini",      # Tiny model: 128 dim, 4 layers
        dataset=data_path,
        epochs=3,               # Just 3 epochs for demo
        batch_size=4,           # Small batch size
        learning_rate=1e-4,     # Slightly higher LR for small data
        output_dir="./output/quickstart",
        max_length=64,          # Short sequences
    )
    
    # Step 4: Train!
    print("\nStep 4: Starting training...")
    print("  (This should complete quickly with the mini model)\n")
    
    results = trainer.train()
    
    # Step 5: Generate some text
    print("\nStep 5: Generating text from trained model...")
    prompts = [
        "Machine learning",
        "The future of",
        "Neural networks",
    ]
    
    for prompt in prompts:
        generated = trainer.generate(
            prompt=prompt,
            max_length=50,
            temperature=0.8,
            do_sample=True,
        )
        
        print(f"\nPrompt: '{prompt}'")
        print(f"Generated: '{generated[0]}'")
    
    # Summary
    print("\n" + "=" * 60)
    print("Quick Start Complete! ✓")
    print("=" * 60)
    print(f"\nResults:")
    print(f"  Final loss:     {results['final_train_loss']:.4f}")
    print(f"  Best val loss:  {results['best_val_loss']:.4f}")
    print(f"  Training time:  {results['total_time_seconds']:.1f}s")
    print(f"  Output saved to: {results['output_dir']}")
    print("\nNext steps:")
    print("  - Try with your own data")
    print("  - Experiment with larger models ('gpt2-small')")
    print("  - Check out other examples!\n")


if __name__ == "__main__":
    main()
