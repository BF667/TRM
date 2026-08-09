"""
Advanced Training Example - Larger Models & Mixed Precision

This example demonstrates:
- Training larger models (GPT-2 Small)
- Mixed precision training (FP16/BF16)
- Gradient checkpointing for memory efficiency
- Custom learning rate schedules
- Weights & Biases logging
- Resuming from checkpoints

Usage:
    python examples/03_advanced_training.py

Note: This example requires a GPU for reasonable training times.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch

from trm import Trainer, DatasetLoader, get_device, print_gpu_info
from trm.config import (
    ModelConfig,
    TrainingConfig,
    DataConfig,
    TRMConfig,
)


def check_gpu():
    """Check if GPU is available and print info."""
    print("\nChecking GPU availability...")
    device = get_device()
    
    if device.type == "cuda":
        print_gpu_info()
        return True
    else:
        print("  ⚠ No GPU found. Training will be slow on CPU.")
        print("  Consider using a smaller model or getting GPU access.\n")
        return False


def create_larger_dataset(num_samples: int = 1000) -> str:
    """Create a larger dataset for meaningful training."""
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    path = data_dir / "large_dataset.jsonl"
    
    if path.exists() and sum(1 for _ in open(path)) >= num_samples:
        print(f"Dataset already exists: {path}")
        return str(path)
    
    # Generate diverse sample texts
    templates = [
        "The concept of {topic} has fascinated researchers for decades.",
        "In the field of {topic}, recent advances have shown promising results.",
        "{Topic} plays a crucial role in modern {field}.",
        "Understanding {topic} requires knowledge of {concept}.",
        "The relationship between {topic1} and {topic2} is complex.",
        "Experts in {field} continue to explore new approaches to {topic}.",
        "The history of {topic} dates back to ancient civilizations.",
        "Modern technology has transformed how we approach {topic}.",
        "Studies have shown that {topic} can significantly impact {outcome}.",
        "The future of {topic} looks bright according to recent research.",
    ]
    
    topics = [
        "artificial intelligence", "machine learning", "deep learning",
        "natural language processing", "computer vision", "robotics",
        "neural networks", "data science", "quantum computing",
        "cognitive science", "linguistics", "philosophy of mind",
        "ethics in AI", "autonomous systems", "human-computer interaction",
        "knowledge representation", "reasoning", "perception",
        "language acquisition", "semantic understanding",
    ]
    
    fields = [
        "computer science", "psychology", "neuroscience", "linguistics",
        "mathematics", "engineering", "philosophy", "biology",
    ]
    
    concepts = [
        "pattern recognition", "statistical learning", "optimization theory",
        "information theory", "cognitive architectures", "representation learning",
    ]
    
    outcomes = [
        "productivity", "decision-making", "creativity", "communication",
        "healthcare outcomes", "educational achievement", "scientific discovery",
    ]
    
    import random
    random.seed(42)
    
    with open(path, 'w') as f:
        for i in range(num_samples):
            template = random.choice(templates)
            text = template.format(
                topic=random.choice(topics),
                Topic=random.choice(topics).title(),
                topic1=random.choice(topics),
                topic2=random.choice(topics),
                field=random.choice(fields),
                concept=random.choice(concepts),
                outcome=random.choice(outcomes),
            )
            f.write(f'{{"text": "{text}"}}\n')
        
        # Add some variety with longer texts
        long_texts = [
            f"The intersection of {random.choice(topics)} and {random.choice(topics)} "
            f"represents one of the most exciting frontiers in contemporary {random.choice(fields)} research. "
            f"Scholars have long debated the implications of combining these disciplines, "
            f"and recent empirical studies suggest that such integration could lead to "
            f"breakthroughs in our understanding of {random.choice(concepts)}."
            
            for _ in range(num_samples // 5)
        ]
        
        for text in long_texts:
            f.write(f'{{"text": "{text}"}}\n')
    
    total_samples = num_samples + len(long_texts)
    print(f"Created dataset: {path} ({total_samples} samples)")
    return str(path)


def demonstrate_mixed_precision():
    """Demonstrate mixed precision configuration."""
    print("\n" + "=" * 60)
    print("Mixed Precision Training Options")
    print("=" * 60 + "\n")
    
    configs = {
        "FP32 (Default)": TrainingConfig(fp16=False, bf16=False),
        "FP16 (Volta+)": TrainingConfig(fp16=True, bf16=False),
        "BF16 (Ampere+)": TrainingConfig(fp16=False, bf16=True),
    }
    
    for name, config in configs.items():
        print(f"{name}:")
        print(f"  FP16: {config.fp16}, BF16: {config.bf16}")
        print(f"  Memory savings: ~50% vs FP32")
        print(f"  Speedup: ~2-3x on supported GPUs")
        print()


def main():
    """Run advanced training example."""
    print("\n" + "=" * 60)
    print("TRM Advanced Training Example")
    print("=" * 60 + "\n")
    
    # Check GPU availability
    has_gpu = check_gpu()
    
    # Step 1: Create larger dataset
    print("Step 1: Creating training dataset...")
    dataset_path = create_larger_dataset(num_samples=500)
    
    # Step 2: Show mixed precision options
    print("\nStep 2: Understanding precision options...")
    demonstrate_mixed_precision()
    
    # Step 3: Configure advanced training
    print("Step 3: Configuring advanced training setup...")
    
    # Choose model size based on available hardware
    if has_gpu:
        gpu_mem = torch.cuda.get_device_properties(0).total_mem / (1024**3)
        if gpu_mem >= 8:
            model_preset = "gpt2-small"  # ~124M params
            batch_size = 8
        else:
            model_preset = "mini"  # Smaller model
            batch_size = 4
    else:
        model_preset = "mini"
        batch_size = 2
    
    print(f"\n  Selected model: {model_preset}")
    print(f"  Batch size: {batch_size}")
    
    # Create comprehensive config
    config = TRMConfig(
        model=ModelConfig.from_preset(model_preset),
        training=TrainingConfig(
            epochs=3,
            batch_size=batch_size,
            gradient_accumulation_steps=4,  # Effective batch size * 4
            learning_rate=3e-4,              # Higher LR for from-scratch
            weight_decay=0.01,
            max_grad_norm=1.0,
            warmup_ratio=0.1,
            lr_scheduler_type="cosine_with_restarts",
            
            # Precision settings
            fp16=has_gpu,                    # Enable if GPU available
            bf16=False,                      # Use BF16 on Ampere+ GPUs
            
            # Memory optimization
            gradient_checkpointing=True,     # Saves significant memory
            
            # Output settings
            output_dir="./output/advanced",
            save_strategy="epoch",
            save_total_limit=3,
            logging_steps=50,
            
            # System
            seed=42,
            dataloader_num_workers=2,
            
            # Optional: W&B logging (set to True to enable)
            use_wandb=False,
            wandb_project="trm-advanced-demo",
        ),
        data=DataConfig(
            dataset_path=dataset_path,
            dataset_format="jsonl",
            text_field="text",
            max_seq_length=128,
            validation_split=0.15,
            preprocessing_num_workers=2,
        ),
    )
    
    # Save config for reference
    config.save_yaml("./output/advanced/config.yaml")
    print("  Saved config to ./output/advanced/config.yaml")
    
    # Step 4: Train
    print("\nStep 4: Starting advanced training...")
    print("  (This may take a few minutes depending on hardware)\n")
    
    trainer = Trainer(config=config)
    results = trainer.train()
    
    # Step 5: Demonstrate generation
    print("\nStep 5: Generating text with trained model...")
    
    prompts = [
        "The future of artificial intelligence",
        "Recent advances in machine learning",
        "Understanding neural networks requires",
    ]
    
    for prompt in prompts:
        generated = trainer.generate(
            prompt=prompt,
            max_length=80,
            temperature=0.9,
            top_k=40,
            top_p=0.95,
            do_sample=True,
        )
        
        print(f"\nPrompt: '{prompt}'")
        print(f"Output: '{generated[0][:200]}...'")
    
    # Summary
    print("\n" + "=" * 60)
    print("Advanced Training Complete! ✓")
    print("=" * 60)
    
    print(f"\nTraining Results:")
    print(f"  Final loss:      {results['final_train_loss']:.4f}")
    print(f"  Best val loss:   {results['best_val_loss']:.4f}")
    print(f"  Total time:      {results['total_time_seconds']:.1f}s")
    print(f"  Output directory: {results['output_dir']}")
    
    print(f"\nCheckpoints saved:")
    output_dir = Path(results['output_dir'])
    for checkpoint in sorted(output_dir.glob("*")):
        if checkpoint.is_dir():
            print(f"  • {checkpoint.name}/")
    
    print("\nNext steps:")
    print("  • Try different model sizes: 'tiny', 'mini', 'gpt2-medium'")
    print("  • Experiment with hyperparameters in config.yaml")
    print("  • Enable W&B logging: set use_wandb=True")
    print("  • Resume training: --resume ./output/advanced/checkpoint-epoch-X\n")


if __name__ == "__main__":
    main()
