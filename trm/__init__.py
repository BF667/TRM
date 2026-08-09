"""
TRM (Train from Scratch) - A Simple, Powerful Python Package for Training LLMs from Scratch

TRM makes it easy to train language models from scratch using Transformers,
supporting both small and large models with custom datasets.

Features:
- Train LLMs from scratch (GPT-2, GPT-Neo, LLaMA-style architectures)
- Support for custom datasets (JSONL, TXT, CSV, HuggingFace datasets)
- Flexible configuration via YAML/JSON
- Automatic mixed precision training (FP16/BF16)
- Gradient checkpointing for memory efficiency
- Distributed training support (DDP)
- Built-in logging with Weights & Biases / TensorBoard integration
- Easy CLI interface

Example:
    >>> from trm import Trainer, ModelConfig, TrainingConfig
    >>> config = TrainingConfig(model_name="gpt2-small", epochs=3)
    >>> trainer = Trainer(config)
    >>> trainer.train(dataset_path="my_data.jsonl")

Author: TRM Team
Version: 1.0.0
License: MIT
"""

__version__ = "1.0.0"
__author__ = "TRM Team"

from trm.config import ModelConfig, TrainingConfig, DataConfig
from trm.trainer import Trainer
from trm.data import DatasetLoader, TextDataset, load_hf_dataset, get_hf_dataset_configs, list_available_columns
from trm.model import ModelFactory
from trm.utils import set_seed, get_device, count_parameters, format_size

__all__ = [
    "__version__",
    "ModelConfig",
    "TrainingConfig", 
    "DataConfig",
    "Trainer",
    "DatasetLoader",
    "TextDataset",
    "ModelFactory",
    # HuggingFace helpers
    "load_hf_dataset",
    "get_hf_dataset_configs", 
    "list_available_columns",
    # Utils
    "set_seed",
    "get_device",
    "count_parameters",
    "format_size",
]
