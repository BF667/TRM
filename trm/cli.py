"""
Command Line Interface for TRM

Provides easy-to-use CLI commands for training LLMs from scratch.
"""

import argparse
import sys
from pathlib import Path
from typing import Optional

from trm import __version__
from trm.config import ModelConfig, TrainingConfig, DataConfig, TRMConfig
from trm.trainer import Trainer, EasyTrainer
from trm.utils import (
    print_system_info,
    print_gpu_info,
    print_dependency_check,
    get_model_info,
    format_size,
)


def create_parser() -> argparse.ArgumentParser:
    """Create argument parser for TRM CLI."""
    parser = argparse.ArgumentParser(
        prog="trm",
        description="TRM (Train from Scratch) - Train LLMs from scratch with ease",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick training with preset model
  trm train --model mini --data my_data.jsonl --epochs 3
  
  # Train with custom config file
  trm train --config config.yaml
  
  # Large model training with mixed precision
  trm train --model gpt2-small --data corpus.txt --fp16 --batch-size 16
  
  # Generate text from trained model
  trm generate --checkpoint ./output/final --prompt "Once upon a time"
  
  # Check system and dependencies
  trm info

For more information, visit: https://github.com/trm-team/trm
        """,
    )
    
    parser.add_argument(
        "--version",
        action="version",
        version=f"TRM v{__version__}",
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Train command
    train_parser = subparsers.add_parser("train", help="Train a language model")
    train_parser = add_train_arguments(train_parser)
    
    # Generate command
    gen_parser = subparsers.add_parser("generate", help="Generate text from a trained model")
    gen_parser = add_generate_arguments(gen_parser)
    
    # Info command
    info_parser = subparsers.add_parser("info", help="Show system information")
    info_parser.add_argument(
        "--gpu", action="store_true", help="Show GPU information"
    )
    info_parser.add_argument(
        "--deps", action="store_true", help="Check dependencies"
    )
    
    # Init command (create template config)
    init_parser = subparsers.add_parser("init", help="Initialize a new project")
    init_parser.add_argument(
        "name",
        nargs="?",
        default=None,
        help="Project name (optional)",
    )
    init_parser.add_argument(
        "--preset",
        choices=["mini", "tiny", "gpt2-small", "gpt2-medium", "gpt2-large"],
        default="mini",
        help="Model size preset (default: mini)",
    )
    
    return parser


def add_train_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add training-specific arguments to parser."""
    
    # Required arguments
    group_required = parser.add_argument_group("Required")
    group_required.add_argument(
        "--data", "-d",
        type=str,
        required=True,
        help="Path to training dataset (JSONL, TXT, CSV, or JSON)",
    )
    
    # Configuration
    group_config = parser.add_argument_group("Configuration")
    group_config.add_argument(
        "--config", "-c",
        type=str,
        help="Path to YAML/JSON configuration file",
    )
    group_config.add_argument(
        "--model", "-m",
        type=str,
        default="mini",
        choices=["mini", "tiny", "gpt2-small", "gpt2-medium", "gpt2-large", 
                 "gpt2-xl", "llama-7b", "llama-13b"],
        help="Model size preset (default: mini)",
    )
    
    # Training parameters
    group_training = parser.add_argument_group("Training Parameters")
    group_training.add_argument(
        "--epochs", "-e",
        type=int,
        default=3,
        help="Number of training epochs (default: 3)",
    )
    group_training.add_argument(
        "--batch-size", "-b",
        type=int,
        default=8,
        help="Training batch size per GPU (default: 8)",
    )
    group_training.add_argument(
        "--learning-rate", "-lr",
        type=float,
        default=5e-5,
        help="Learning rate (default: 5e-5)",
    )
    group_training.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Maximum sequence length (default: 512)",
    )
    group_training.add_argument(
        "--warmup-ratio",
        type=float,
        default=0.06,
        help="Fraction of steps for warmup (default: 0.06)",
    )
    group_training.add_argument(
        "--weight-decay",
        type=float,
        default=0.01,
        help="Weight decay (default: 0.01)",
    )
    
    # Precision & Memory
    group_precision = parser.add_argument_group("Precision & Memory")
    group_precision.add_argument(
        "--fp16",
        action="store_true",
        help="Use FP16 mixed precision training",
    )
    group_precision.add_argument(
        "--bf16",
        action="store_true",
        help="Use BF16 mixed precision training (Ampere+ GPUs)",
    )
    group_precision.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Enable gradient checkpointing (saves memory, slower)",
    )
    group_precision.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=1,
        help="Gradient accumulation steps (default: 1)",
    )
    
    # Output
    group_output = parser.add_argument_group("Output")
    group_output.add_argument(
        "--output-dir", "-o",
        type=str,
        default="./output",
        help="Output directory (default: ./output)",
    )
    group_output.add_argument(
        "--save-strategy",
        choices=["epoch", "steps", "no"],
        default="epoch",
        help="When to save checkpoints (default: epoch)",
    )
    group_output.add_argument(
        "--save-steps",
        type=int,
        default=500,
        help="Save every N steps (if save_strategy=steps)",
    )
    group_output.add_argument(
        "--logging-steps",
        type=int,
        default=100,
        help="Log metrics every N steps (default: 100)",
    )
    
    # Data options
    group_data = parser.add_argument_group("Data Options")
    group_data.add_argument(
        "--format",
        dest="dataset_format",
        choices=["jsonl", "txt", "csv", "json"],
        default=None,
        help="Dataset format (auto-detected if not specified)",
    )
    group_data.add_argument(
        "--text-field",
        type=str,
        default="text",
        help="Field name containing text in JSON/CSV (default: text)",
    )
    group_data.add_argument(
        "--validation-data",
        type=str,
        help="Path to separate validation dataset",
    )
    group_data.add_argument(
        "--validation-split",
        type=float,
        default=0.1,
        help="Fraction of data for validation (default: 0.1)",
    )
    
    # System
    group_system = parser.add_argument_group("System")
    group_system.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    group_system.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu", "mps"],
        default="auto",
        help="Device to use (default: auto)",
    )
    group_system.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Data loading workers (default: 4)",
    )
    
    # Logging
    group_logging = parser.add_argument_group("Logging")
    group_logging.add_argument(
        "--wandb",
        action="store_true",
        help="Enable Weights & Biases logging",
    )
    group_logging.add_argument(
        "--wandb-project",
        type=str,
        default="trm-training",
        help="W&B project name",
    )
    group_logging.add_argument(
        "--run-name",
        type=str,
        help="Name for this training run",
    )
    
    # Resume
    group_resume = parser.add_argument_group("Resume")
    group_resume.add_argument(
        "--resume",
        type=str,
        help="Path to checkpoint to resume from",
    )
    
    return parser


def add_generate_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add generation-specific arguments to parser."""
    
    parser.add_argument(
        "--checkpoint", "-c",
        type=str,
        required=True,
        help="Path to model checkpoint directory",
    )
    parser.add_argument(
        "--prompt", "-p",
        type=str,
        required=True,
        help="Text prompt for generation",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=200,
        help="Maximum length of generated text (default: 200)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature (default: 0.8)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=50,
        help="Top-k sampling (default: 50)",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.95,
        help="Nucleus sampling probability (default: 0.95)",
    )
    parser.add_argument(
        "--num-sequences",
        type=int,
        default=1,
        help="Number of sequences to generate (default: 1)",
    )
    parser.add_argument(
        "--greedy",
        action="store_true",
        help="Use greedy decoding (no sampling)",
    )
    
    return parser


def cmd_train(args: argparse.Namespace) -> int:
    """Execute train command."""
    print("\n" + "=" * 60)
    print("TRM - Train From Scratch")
    print("=" * 60 + "\n")
    
    try:
        # Load config file if provided
        if args.config:
            config_path = Path(args.config)
            if config_path.suffix in [".yaml", ".yml"]:
                config = TRMConfig.load_yaml(config_path)
            else:
                config = TRMConfig.load_json(config_path)
            
            # Override with CLI arguments
            config.data.dataset_path = args.data
            if args.epochs:
                config.training.epochs = args.epochs
            if args.batch_size:
                config.training.batch_size = args.batch_size
            if args.learning_rate:
                config.training.learning_rate = args.learning_rate
            if args.fp16:
                config.training.fp16 = True
            if args.bf16:
                config.training.bf16 = True
            if args.output_dir:
                config.training.output_dir = args.output_dir
        else:
            # Build config from CLI arguments
            model_config = ModelConfig.from_preset(args.model)
            
            training_config = TrainingConfig(
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                output_dir=args.output_dir,
                fp16=args.fp16,
                bf16=args.bf16,
                gradient_checkpointing=args.gradient_checkpointing,
                gradient_accumulation_steps=args.gradient_accumulation_steps,
                save_strategy=args.save_strategy,
                save_steps=args.save_steps,
                logging_steps=args.logging_steps,
                seed=args.seed,
                device=args.device,
                dataloader_num_workers=args.workers,
                warmup_ratio=args.warmup_ratio,
                weight_decay=args.weight_decay,
                use_wandb=args.wandb,
                wandb_project=args.wandb_project,
                run_name=args.run_name,
                resume_from_checkpoint=args.resume,
            )
            
            data_config = DataConfig(
                dataset_path=args.data,
                dataset_format=args.dataset_format or "jsonl",
                text_field=args.text_field,
                max_seq_length=args.max_length,
                validation_file=args.validation_data,
                validation_split=args.validation_split,
            )
            
            config = TRMConfig(
                model=model_config,
                training=training_config,
                data=data_config,
            )
        
        # Create trainer and start training
        trainer = Trainer(config=config)
        results = trainer.train()
        
        print("\n✓ Training completed successfully!")
        print(f"  Output directory: {results['output_dir']}")
        print(f"  Final loss: {results['final_train_loss']:.4f}")
        
        return 0
        
    except FileNotFoundError as e:
        print(f"\n✗ Error: {e}")
        return 1
    except ValueError as e:
        print(f"\n✗ Error: {e}")
        return 2
    except KeyboardInterrupt:
        print("\n\n✗ Training interrupted by user.")
        return 130
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        return 1


def cmd_generate(args: argparse.Namespace) -> int:
    """Execute generate command."""
    try:
        from trm.model import load_model_from_checkpoint
        
        print(f"\nLoading model from {args.checkpoint}...")
        model, tokenizer = load_model_from_checkpoint(args.checkpoint)
        
        # Determine device
        import torch
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        
        print(f"Generating {args.num_sequences} sequence(s)...\n")
        
        inputs = tokenizer(
            args.prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=args.max_length,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                do_sample=not args.greedy,
                num_return_sequences=args.num_sequences,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        
        for i, output in enumerate(outputs):
            text = tokenizer.decode(output, skip_special_tokens=True)
            print(f"\n--- Generated Text {i+1} ---\n")
            print(text)
            print()
        
        return 0
        
    except Exception as e:
        print(f"Error: {e}")
        return 1


def cmd_info(args: argparse.Namespace) -> int:
    """Execute info command."""
    print("\n" + "=" * 60)
    print("TRM - System Information")
    print("=" * 60)
    
    if args.gpu or (not args.gpu and not args.deps):
        print_gpu_info()
    
    if args.deps or (not args.gpu and not args.deps):
        print_dependency_check()
    
    print_system_info()
    
    return 0


def cmd_init(args: argparse.Namespace) -> int:
    """Execute init command to create a new project."""
    project_name = args.name or "my_trm_project"
    preset = args.preset
    
    print(f"\nInitializing new TRM project: {project_name}")
    
    # Create project structure
    base_dir = Path.cwd() / project_name
    dirs = [
        base_dir / "data",
        base_dir / "configs",
        base_dir / "output",
        base_dir / "logs",
    ]
    
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
        print(f"  Created: {d.relative_to(Path.cwd())}")
    
    # Create sample config
    config = TRMConfig(
        model=ModelConfig.from_preset(preset),
        training=TrainingConfig(),
        data=DataConfig(dataset_path="data/train.jsonl"),
    )
    
    config_path = base_dir / "configs" / "config.yaml"
    config.save_yaml(config_path)
    print(f"  Created: {config_path.relative_to(Path.cwd())}")
    
    # Create sample dataset
    sample_data = base_dir / "data" / "train.jsonl"
    with open(sample_data, 'w') as f:
        f.write('{"text": "Hello, world! This is a sample sentence."}\n')
        f.write('{"text": "Machine learning is fascinating."}\n')
        f.write('{"text": "Language models can generate coherent text."}\n')
    print(f"  Created: {sample_data.relative_to(Path.cwd())} (sample)")
    
    # Create .gitignore
    gitignore = base_dir / ".gitignore"
    gitignore.write_text("""# Output files
output/
*.pt
*.bin

# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
env/
venv/

# Logs
logs/
*.log

# IDE
.idea/
.vscode/
""")
    print(f"  Created: {gitignore.relative_to(Path.cwd())}")
    
    # Create README
    readme = base_dir / "README.md"
    readme.write_text(f"""# {project_name}

TRM Project - Training Language Models from Scratch

## Quick Start

```bash
# Add your training data to data/train.jsonl
# Format: one JSON object per line with a "text" field

# Install dependencies
pip install torch transformers pyyaml numpy datasets

# Train the model
trm train --config configs/config.yaml

# Or customize:
trm train --model {preset} --data data/train.jsonl --epochs 10 --output ./output
```

## Project Structure

```
{project_name}/
├── data/           # Training data
├── configs/        # Configuration files
├── output/         # Model checkpoints
├── logs/           # Training logs
└── README.md       # This file
```

## Next Steps

1. Replace `data/train.jsonl` with your actual training data
2. Adjust `configs/config.yaml` for your needs
3. Run `trm train` to start training
4. Use `trm generate` to test your trained model

## Resources

- [TRM Documentation](https://github.com/trm-team/trm)
- [HuggingFace Transformers](https://huggingface.co/docs/transformers/)
""")
    print(f"  Created: {readme.relative_to(Path.cwd())}")
    
    print(f"\n✓ Project '{project_name}' initialized!")
    print(f"\nNext steps:")
    print(f"  cd {project_name}")
    print(f"  # Add your data to data/train.jsonl")
    print(f"  trm train --config configs/config.yaml\n")
    
    return 0


def main(argv: Optional[list] = None) -> int:
    """Main entry point for CLI."""
    parser = create_parser()
    args = parser.parse_args(argv)
    
    if args.command is None:
        parser.print_help()
        return 0
    
    # Route to appropriate handler
    handlers = {
        "train": cmd_train,
        "generate": cmd_generate,
        "info": cmd_info,
        "init": cmd_init,
    }
    
    handler = handlers.get(args.command)
    if handler:
        return handler(args)
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
