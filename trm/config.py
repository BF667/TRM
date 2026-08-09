"""
Configuration Module for TRM

Provides flexible configuration classes for model, training, and data settings.
Supports YAML/JSON loading and sensible defaults for stress-free training.
"""

from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict, Any, Union
from pathlib import Path
import json
import yaml


@dataclass
class ModelConfig:
    """
    Configuration for the language model architecture.
    
    Attributes:
        model_type: Type of model architecture ('gpt2', 'gpt-neo', 'llama', 'custom')
        vocab_size: Size of vocabulary (for training from scratch)
        hidden_size: Hidden dimension size
        num_hidden_layers: Number of transformer layers
        num_attention_heads: Number of attention heads
        intermediate_size: Size of feed-forward network (usually 4x hidden_size)
        max_position_embeddings: Maximum sequence length
        dropout: Dropout probability for attention and FFN
        layer_norm_eps: Layer normalization epsilon
        activation_function: Activation function ('gelu', 'relu', 'silu', 'swiglu')
        use_bias: Whether to use bias in linear layers
        tie_word_embeddings: Tie input and output embeddings
        
    Example:
        >>> config = ModelConfig(model_type='gpt2', hidden_size=768, num_hidden_layers=12)
        >>> config.to_dict()  # Convert to dictionary
    """
    # Model Architecture
    model_type: str = "gpt2"
    vocab_size: int = 50257  # GPT-2 default, can be customized
    hidden_size: int = 768
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    intermediate_size: int = 3072  # Usually 4 * hidden_size
    max_position_embeddings: int = 1024
    
    # Regularization
    dropout: float = 0.1
    layer_norm_eps: float = 1e-5
    
    # Activation
    activation_function: str = "gelu"  # gelu, relu, silu, swiglu
    
    # Advanced
    use_bias: bool = True
    tie_word_embeddings: bool = True
    
    # For pretrained models (optional)
    pretrained_model_name_or_path: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "ModelConfig":
        """Create config from dictionary."""
        return cls(**config_dict)
    
    def save(self, path: Union[str, Path]) -> None:
        """Save config to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> "ModelConfig":
        """Load config from JSON file."""
        with open(path, 'r') as f:
            return cls.from_dict(json.load(f))
    
    # Preset configurations for common model sizes
    PRESETS = {
        "gpt2-small": dict(
            model_type="gpt2",
            hidden_size=768,
            num_hidden_layers=12,
            num_attention_heads=12,
            intermediate_size=3072,
            max_position_embeddings=1024,
        ),
        "gpt2-medium": dict(
            model_type="gpt2",
            hidden_size=1024,
            num_hidden_layers=24,
            num_attention_heads=16,
            intermediate_size=4096,
            max_position_embeddings=1024,
        ),
        "gpt2-large": dict(
            model_type="gpt2",
            hidden_size=1280,
            num_hidden_layers=36,
            num_attention_heads=20,
            intermediate_size=5120,
            max_position_embeddings=1024,
        ),
        "gpt2-xl": dict(
            model_type="gpt2",
            hidden_size=1600,
            num_hidden_layers=48,
            num_attention_heads=25,
            intermediate_size=6400,
            max_position_embeddings=1024,
        ),
        "mini": dict(
            model_type="gpt2",
            hidden_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            intermediate_size=512,
            max_position_embeddings=512,
            dropout=0.0,
        ),
        "tiny": dict(
            model_type="gpt2",
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=256,
            max_position_embeddings=256,
            dropout=0.0,
        ),
        "llama-7b": dict(
            model_type="llama",
            hidden_size=4096,
            num_hidden_layers=32,
            num_attention_heads=32,
            intermediate_size=11008,
            max_position_embeddings=2048,
            activation_function="swiglu",
            tie_word_embeddings=False,
        ),
        "llama-13b": dict(
            model_type="llama",
            hidden_size=5120,
            num_hidden_layers=40,
            num_attention_heads=40,
            intermediate_size=13824,
            max_position_embeddings=2048,
            activation_function="swiglu",
            tie_word_embeddings=False,
        ),
    }
    
    @classmethod
    def from_preset(cls, preset_name: str) -> "ModelConfig":
        """
        Create config from a preset name.
        
        Args:
            preset_name: Name of the preset ('gpt2-small', 'mini', 'tiny', etc.)
            
        Returns:
            ModelConfig instance with preset values
            
        Raises:
            ValueError: If preset name is not found
        """
        preset_name = preset_name.lower()
        if preset_name not in cls.PRESETS:
            available = ", ".join(cls.PRESETS.keys())
            raise ValueError(f"Unknown preset '{preset_name}'. Available presets: {available}")
        return cls(**cls.PRESETS[preset_name])


@dataclass
class TrainingConfig:
    """
    Configuration for training settings.
    
    Attributes:
        output_dir: Directory to save model checkpoints and logs
        epochs: Number of training epochs
        batch_size: Training batch size per GPU
        gradient_accumulation_steps: Steps to accumulate gradients
        learning_rate: Peak learning rate
        weight_decay: Weight decay for AdamW optimizer
        max_grad_norm: Maximum gradient norm for clipping
        warmup_steps: Number of warmup steps for learning rate scheduler
        lr_scheduler_type: Type of LR scheduler ('linear', 'cosine', 'constant')
        fp16: Use FP16 mixed precision
        bf16: Use BF16 mixed precision (preferred on Ampere+ GPUs)
        gradient_checkpointing: Enable gradient checkpointing to save memory
        dataloader_num_workers: Number of data loading workers
        save_strategy: When to save checkpoints ('steps', 'epoch', 'no')
        save_steps: Save every N steps (if strategy is 'steps')
        save_total_limit: Maximum number of checkpoints to keep
        logging_steps: Log metrics every N steps
        eval_strategy: When to evaluate ('steps', 'epoch', 'no')
        eval_steps: Evaluate every N steps
        seed: Random seed for reproducibility
        device: Device to train on ('auto', 'cuda', 'cpu')
        distributed: Use Distributed Data Parallel (DDP)
        use_wandb: Enable Weights & Biases logging
        wandb_project: W&B project name
        run_name: Name for this training run
        resume_from_checkpoint: Path to checkpoint to resume from
        
    Example:
        >>> config = TrainingConfig(epochs=3, batch_size=8, learning_rate=5e-5)
    """
    # Output & Saving
    output_dir: str = "./output"
    save_strategy: str = "epoch"
    save_steps: int = 500
    save_total_limit: int = 3
    resume_from_checkpoint: Optional[str] = None
    
    # Training Parameters
    epochs: int = 3
    batch_size: int = 8
    gradient_accumulation_steps: int = 1
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.06  # Warmup as ratio of total steps
    warmup_steps: Optional[int] = None  # Override warmup_ratio if set
    lr_scheduler_type: str = "cosine"  # linear, cosine, constant, cosine_with_restarts
    
    # Precision & Memory
    fp16: bool = False
    bf16: bool = False
    gradient_checkpointing: bool = False
    
    # Data Loading
    dataloader_num_workers: int = 4
    dataloader_pin_memory: bool = True
    
    # Evaluation
    eval_strategy: str = "epoch"
    eval_steps: int = 500
    
    # Logging
    logging_steps: int = 100
    use_wandb: bool = False
    wandb_project: str = "trm-training"
    run_name: Optional[str] = None
    
    # System
    seed: int = 42
    device: str = "auto"  # auto, cuda, cpu, mps
    distributed: bool = False
    
    # Advanced
    optim: str = "adamw_torch"  # adamw_torch, adamw_apex_fused, adafactor
    max_train_samples: Optional[int] = None  # Limit training samples (for debugging)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "TrainingConfig":
        """Create config from dictionary."""
        return cls(**config_dict)
    
    def save(self, path: Union[str, Path]) -> None:
        """Save config to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> "TrainingConfig":
        """Load config from JSON file."""
        with open(path, 'r') as f:
            return cls.from_dict(json.load(f))


@dataclass 
class DataConfig:
    """
    Configuration for data processing.
    
    Attributes:
        dataset_path: Path to dataset file or HuggingFace dataset name
        dataset_format: Format of dataset ('jsonl', 'txt', 'csv', 'hf', 'json')
        text_field: Field name containing text data (for JSON/JSONL/CSV)
        max_seq_length: Maximum sequence length for tokenization
        truncation: Truncate sequences longer than max_seq_length
        padding: Padding strategy ('max_length', 'longest', 'do_not_pad')
        mlm_probability: Probability for masked language modeling (if applicable)
        validation_split: Fraction of data to use for validation (0-1)
        validation_file: Separate validation file (overrides validation_split)
        preprocessing_num_workers: Number of workers for text preprocessing
        line_by_line: Process text file line by line (True) or as chunks (False)
        hf_config: HuggingFace dataset config/subset name (e.g., 'CC-MAIN-2013-20')
        streaming: Use streaming mode for large HuggingFace datasets
        
    Example:
        >>> # Local file
        >>> config = DataConfig(dataset_path="data.jsonl", max_seq_length=512)
        
        >>> # HuggingFace dataset with config
        >>> config = DataConfig(
        ...     dataset_path="HuggingFaceFW/fineweb-edu",
        ...     dataset_format="hf",
        ...     hf_config="CC-MAIN-2013-20",
        ...     text_field="text"
        ... )
    """
    # Dataset Source
    dataset_path: str = ""
    dataset_format: str = "jsonl"  # jsonl, txt, csv, hf, json
    text_field: str = "text"  # Field containing text in JSON/CSV
    
    # Tokenization
    max_seq_length: int = 512
    truncation: bool = True
    padding: bool = True  # Will use dynamic padding (longest in batch)
    
    # Validation
    validation_split: float = 0.1  # 10% for validation by default
    validation_file: Optional[str] = None
    
    # Processing
    preprocessing_num_workers: int = 4
    line_by_line: bool = True  # For txt files
    
    # Tokenizer (optional, uses default if None)
    tokenizer_name: Optional[str] = None  # Custom tokenizer path/name
    special_tokens: Optional[Dict[str, str]] = None  # Additional special tokens
    
    # HuggingFace Dataset Options
    hf_config: Optional[str] = None  # Dataset config/subset (e.g., 'CC-MAIN-2013-20')
    hf_split: str = "train"  # Which split to load ('train', 'validation', 'test')
    streaming: bool = False  # Use streaming for large datasets
    trust_remote_code: bool = False  # Trust remote code when loading HF datasets
    max_samples: Optional[int] = None  # Limit samples loaded from HF datasets
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "DataConfig":
        """Create config from dictionary."""
        return cls(**config_dict)
    
    def save(self, path: Union[str, Path]) -> None:
        """Save config to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> "DataConfig":
        """Load config from JSON file."""
        with open(path, 'r') as f:
            return cls.from_dict(json.load(f))


@dataclass
class TRMConfig:
    """
    Master configuration combining all configs.
    
    This is the main configuration class that combines ModelConfig,
    TrainingConfig, and DataConfig into a single object.
    
    Example:
        >>> config = TRMConfig.load("configs/my_config.yaml")
        >>> trainer = Trainer(config)
    """
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert all configs to nested dictionary."""
        return {
            "model": self.model.to_dict(),
            "training": self.training.to_dict(),
            "data": self.data.to_dict(),
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "TRMConfig":
        """Create config from nested dictionary."""
        return cls(
            model=ModelConfig.from_dict(config_dict.get("model", {})),
            training=TrainingConfig.from_dict(config_dict.get("training", {})),
            data=DataConfig.from_dict(config_dict.get("data", {})),
        )
    
    def save_yaml(self, path: Union[str, Path]) -> None:
        """Save config to YAML file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)
    
    @classmethod
    def load_yaml(cls, path: Union[str, Path]) -> "TRMConfig":
        """Load config from YAML file."""
        with open(path, 'r') as f:
            return cls.from_dict(yaml.safe_load(f))
    
    def save_json(self, path: Union[str, Path]) -> None:
        """Save config to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load_json(cls, path: Union[str, Path]) -> "TRMConfig":
        """Load config from JSON file."""
        with open(path, 'r') as f:
            return cls.from_dict(json.load(f))
