"""
Model Utilities Module for TRM

Provides model creation, initialization, and management utilities.
Supports creating models from scratch or loading pretrained checkpoints.
"""

import math
import torch
import torch.nn as nn
from typing import Optional, Dict, Any, List, Union
from pathlib import Path

from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    GPT2Config,
    GPT2LMHeadModel,
    GPT2Tokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from trm.config import ModelConfig


class ModelFactory:
    """
    Factory class for creating and managing language models.
    
    Supports creating models from scratch with custom configurations
    or loading pretrained models.
    
    Example:
        >>> factory = ModelFactory(ModelConfig.from_preset('gpt2-small'))
        >>> model, tokenizer = factory.create_model_and_tokenizer()
        >>> print(f"Model has {count_parameters(model)} parameters")
    """
    
    def __init__(self, config: ModelConfig):
        """
        Initialize model factory.
        
        Args:
            config: ModelConfig instance defining model architecture
        """
        self.config = config
    
    def create_config(self) -> AutoConfig:
        """Create HuggingFace config from ModelConfig."""
        if self.config.model_type == "gpt2":
            return GPT2Config(
                vocab_size=self.config.vocab_size,
                n_positions=self.config.max_position_embeddings,
                n_embd=self.config.hidden_size,
                n_layer=self.config.num_hidden_layers,
                n_head=self.config.num_attention_heads,
                n_inner=self.config.intermediate_size,
                activation_function=self.config.activation_function,
                resid_pdrop=self.config.dropout,
                embd_pdrop=self.config.dropout,
                attn_pdrop=self.config.dropout,
                layer_norm_epsilon=self.config.layer_norm_eps,
                bos_token_id=50256,
                eos_token_id=50256,
            )
        elif self.config.model_type == "llama":
            # LLaMA-style configuration
            return AutoConfig.for_model(
                "llama",
                vocab_size=self.config.vocab_size,
                hidden_size=self.config.hidden_size,
                intermediate_size=self.config.intermediate_size,
                num_hidden_layers=self.config.num_hidden_layers,
                num_attention_heads=self.config.num_attention_heads,
                max_position_embeddings=self.config.max_position_embeddings,
                rms_norm_eps=self.config.layer_norm_eps,
                hidden_act=self.config.activation_function,
                dropout=self.config.dropout,
                tie_word_embeddings=self.config.tie_word_embeddings,
            )
        else:
            # Generic configuration using AutoConfig
            return AutoConfig(
                vocab_size=self.config.vocab_size,
                hidden_size=self.config.hidden_size,
                num_hidden_layers=self.config.num_hidden_layers,
                num_attention_heads=self.config.num_attention_heads,
                intermediate_size=self.config.intermediate_size,
                max_position_embeddings=self.config.max_position_embeddings,
                hidden_act=self.config.activation_function,
                dropout=self.config.dropout,
                layer_norm_eps=self.config.layer_norm_eps,
                tie_word_embeddings=self.config.tie_word_embeddings,
            )
    
    def create_model(self) -> PreTrainedModel:
        """
        Create a fresh model from scratch (randomly initialized).
        
        Returns:
            Initialized model ready for training
        """
        print(f"Creating {self.config.model_type} model from scratch...")
        print(f"  Hidden size: {self.config.hidden_size}")
        print(f"  Layers: {self.config.num_hidden_layers}")
        print(f"  Attention heads: {self.config.num_attention_heads}")
        
        if self.config.pretrained_model_name_or_path:
            # Load pretrained and potentially modify
            print(f"  Loading base: {self.config.pretrained_model_name_or_path}")
            model = AutoModelForCausalLM.from_pretrained(
                self.config.pretrained_model_name_or_path,
            )
            
            # Resize vocab if needed
            if self.config.vocab_size != model.config.vocab_size:
                print(f"  Resizing vocabulary: {model.config.vocab_size} -> {self.config.vocab_size}")
                model.resize_token_embeddings(self.config.vocab_size)
            
            return model
        
        # Create from scratch based on type
        if self.config.model_type == "gpt2":
            config = self.create_config()
            model = GPT2LMHeadModel(config)
        else:
            # Use generic approach for other architectures
            config = self.create_config()
            try:
                model = AutoModelForCausalLM.from_config(config)
            except Exception:
                # Fallback to GPT-2 style
                print("  Warning: Falling back to GPT2 architecture")
                config = GPT2Config(
                    vocab_size=self.config.vocab_size,
                    n_positions=config.max_position_embeddings if hasattr(config, 'max_position_embeddings') else self.config.max_position_embeddings,
                    n_embd=config.hidden_size if hasattr(config, 'hidden_size') else self.config.hidden_size,
                    n_layer=config.num_hidden_layers if hasattr(config, 'num_hidden_layers') else self.config.num_hidden_layers,
                    n_head=config.num_attention_heads if hasattr(config, 'num_attention_heads') else self.config.num_attention_heads,
                    n_inner=config.intermediate_size if hasattr(config, 'intermediate_size') else self.config.intermediate_size,
                    activation_function=getattr(config, 'hidden_act', self.config.activation_function),
                )
                model = GPT2LMHeadModel(config)
        
        # Initialize weights properly
        self._init_weights(model)
        
        return model
    
    def _init_weights(self, model: PreTrainedModel) -> None:
        """
        Initialize model weights for training from scratch.
        
        Uses proper initialization schemes for transformer models.
        """
        print("  Initializing weights...")
        
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                # Special initialization for output projection
                if "c_proj" in name and "attn" in name:
                    # Output projection: init as zero for stability at start
                    nn.init.normal_(module.weight, mean=0.0, std=0.02 / math.sqrt(2 * self.config.num_hidden_layers))
                else:
                    nn.init.normal_(module.weight, mean=0.0, std=0.02)
                
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
                    
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
    
    def create_tokenizer(self) -> PreTrainedTokenizerBase:
        """
        Create tokenizer for the model.
        
        Returns:
            Tokenizer instance matching the model's vocabulary
        """
        if self.config.tokenizer_name:
            print(f"Loading custom tokenizer: {self.config.tokenizer_name}")
            return AutoTokenizer.from_pretrained(self.config.tokenizer_name)
        
        if self.config.model_type == "gpt2":
            # Use GPT-2 tokenizer (BPE)
            print("Using GPT-2 tokenizer")
            tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        else:
            # Default to GPT-2 tokenizer for training from scratch
            print("Using default GPT-2 tokenizer")
            try:
                tokenizer = AutoTokenizer.from_pretrained("gpt2")
            except Exception:
                # Create a basic tokenizer
                from transformers import CharTokenizer
                print("Warning: Creating basic character-level tokenizer")
                tokenizer = CharTokenizer()
        
        # Set special tokens if not set
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # Add custom special tokens if specified
        if self.config.special_tokens:
            special_tokens = list(self.config.special_tokens.values())
            existing_count = len(tokenizer)
            tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})
            new_count = len(tokenizer)
            if new_count > existing_count:
                print(f"  Added {new_count - existing_count} special tokens")
        
        return tokenizer
    
    def create_model_and_tokenizer(self) -> tuple:
        """
        Create both model and tokenizer together.
        
        Returns:
            Tuple of (model, tokenizer)
        """
        model = self.create_model()
        tokenizer = self.create_tokenizer()
        
        # Ensure embedding size matches tokenizer
        model.resize_token_embeddings(len(tokenizer))
        
        return model, tokenizer


def load_model_from_checkpoint(
    checkpoint_path: Union[str, Path],
) -> tuple:
    """
    Load model and tokenizer from a saved checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint directory
        
    Returns:
        Tuple of (model, tokenizer)
    """
    checkpoint_path = Path(checkpoint_path)
    
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    print(f"Loading model from {checkpoint_path}")
    
    # Load model
    model = AutoModelForCausalLM.from_pretrained(checkpoint_path)
    
    # Load tokenizer
    tokenizer_path = checkpoint_path / "tokenizer.json"
    if tokenizer_path.exists():
        tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
    else:
        # Fallback to default
        print("Warning: No tokenizer found in checkpoint, using default")
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
    
    return model, tokenizer


def save_model_checkpoint(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    output_dir: Union[str, Path],
    save_tokenizer: bool = True,
) -> None:
    """
    Save model checkpoint.
    
    Args:
        model: Model to save
        tokenizer: Tokenizer to save
        output_dir: Directory to save to
        save_tokenizer: Whether to save tokenizer
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Saving model to {output_dir}")
    
    # Save model
    model.save_pretrained(output_dir)
    
    # Save tokenizer
    if save_tokenizer:
        tokenizer.save_pretrained(output_dir)


def count_parameters(model: nn.Module, only_trainable: bool = False) -> int:
    """
    Count model parameters.
    
    Args:
        model: PyTorch model
        only_trainable: Only count trainable parameters
        
    Returns:
        Number of parameters
    """
    if only_trainable:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def format_size(num_parameters: int) -> str:
    """
    Format parameter count as human-readable string.
    
    Args:
        num_parameters: Number of parameters
        
    Returns:
        Formatted string (e.g., "124.5M", "1.2B")
    """
    if num_parameters >= 1e9:
        return f"{num_parameters / 1e9:.2f}B"
    elif num_parameters >= 1e6:
        return f"{num_parameters / 1e6:.2f}M"
    elif num_parameters >= 1e3:
        return f"{num_parameters / 1e3:.2f}K"
    else:
        return str(num_parameters)


def get_model_info(model: PreTrainedModel) -> Dict[str, Any]:
    """
        Get comprehensive information about a model.
        
        Args:
            model: The model to analyze
            
        Returns:
            Dictionary containing model information
        """
    total_params = count_parameters(model)
    trainable_params = count_parameters(model, only_trainable=True)
    
    # Get model size in memory (approximate)
    param_size = total_params * 4  # float32 = 4 bytes
    grad_size = trainable_params * 4  # gradients
    optimizer_state_size = trainable_params * 8  # Adam states (2x params)
    
    total_memory_gb = (param_size + grad_size + optimizer_state_size) / (1024 ** 3)
    
    info = {
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "total_parameters_formatted": format_size(total_params),
        "trainable_parameters_formatted": format_size(trainable_params),
        "estimated_memory_gb": round(total_memory_gb, 2),
        "model_type": type(model).__name__,
        "config": {
            k: v for k, v in model.config.to_dict().items() 
            if isinstance(v, (int, float, str, bool))
        },
    }
    
    return info


def print_model_summary(model: PreTrainedModel) -> None:
    """
    Print a human-readable summary of the model.
    
    Args:
        model: Model to summarize
    """
    info = get_model_info(model)
    
    print("\n" + "=" * 60)
    print("MODEL SUMMARY")
    print("=" * 60)
    print(f"Type:              {info['model_type']}")
    print(f"Total Parameters:  {info['total_parameters_formatted']}")
    print(f"Trainable Params:  {info['trainable_parameters_formatted']}")
    print(f"Est. Memory (FP32): ~{info['estimated_memory_gb']} GB")
    print("-" * 60)
    
    # Print key config values
    config = info['config']
    key_keys = ['vocab_size', 'hidden_size', 'num_hidden_layers', 
                'num_attention_heads', 'max_position_embeddings']
    
    for key in key_keys:
        if key in config:
            print(f"{key:25s}: {config[key]}")
    
    print("=" * 60 + "\n")


class ModelProfiler:
    """
    Simple profiler for analyzing model characteristics.
    
    Useful for understanding model architecture before training.
    """
    
    @staticmethod
    def analyze_layers(model: PreTrainedModel) -> List[Dict[str, Any]]:
        """
        Analyze each layer of the model.
        
        Args:
            model: Model to analyze
            
        Returns:
            List of layer information dictionaries
        """
        layers = []
        
        for name, module in model.named_modules():
            if isinstance(module, (nn.Linear, nn.Embedding, nn.LayerNorm)):
                layer_info = {
                    "name": name,
                    "type": type(module).__name__,
                    "parameters": sum(p.numel() for p in module.parameters()),
                    "trainable": all(p.requires_grad for p in module.parameters()),
                }
                layers.append(layer_info)
        
        return layers
    
    @staticmethod
    def get_parameter_distribution(model: PreTrainedModel) -> Dict[str, int]:
        """
        Get parameter count by layer type.
        
        Args:
            model: Model to analyze
            
        Returns:
            Dictionary mapping layer types to parameter counts
        """
        distribution = {}
        
        for module in model.modules():
            type_name = type(module).__name__
            params = sum(p.numel() for p in module.parameters())
            if params > 0:  # Skip containers with no params
                distribution[type_name] = distribution.get(type_name, 0) + params
        
        return distribution
