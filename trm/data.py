"""
Data Processing Module for TRM

Handles loading and preprocessing of custom datasets for LLM training.
Supports multiple formats: JSONL, TXT, CSV, JSON, and HuggingFace datasets.
"""

import json
import csv
from typing import Optional, List, Dict, Any, Callable, Iterator, Union
from pathlib import Path
from dataclasses import dataclass
import random

import torch
from torch.utils.data import Dataset, DataLoader, RandomSampler, SequentialSampler
from transformers import PreTrainedTokenizerBase

from trm.config import DataConfig


@dataclass
class TextSample:
    """A single text sample for training."""
    text: str
    metadata: Optional[Dict[str, Any]] = None


class DatasetLoader:
    """
    Universal dataset loader supporting multiple formats.
    
    Supports:
        - JSONL: Each line is a JSON object with a text field
        - TXT: Plain text file (line-by-line or chunked)
        - CSV: CSV file with header and text column
        - JSON: Array of objects or single object with 'data' key
        - HuggingFace: Dataset name from HuggingFace Hub
    
    Example:
        >>> loader = DatasetLoader(format="jsonl", text_field="content")
        >>> samples = loader.load("my_data.jsonl")
        >>> print(f"Loaded {len(samples)} samples")
    """
    
    def __init__(
        self,
        format: str = "jsonl",
        text_field: str = "text",
        encoding: str = "utf-8",
        max_samples: Optional[int] = None,
    ):
        """
        Initialize dataset loader.
        
        Args:
            format: Dataset format ('jsonl', 'txt', 'csv', 'hf', 'json')
            text_field: Field name containing text data
            encoding: File encoding
            max_samples: Maximum number of samples to load (for debugging)
        """
        self.format = format.lower()
        self.text_field = text_field
        self.encoding = encoding
        self.max_samples = max_samples
        
        # Validate format
        valid_formats = ["jsonl", "txt", "csv", "hf", "json"]
        if self.format not in valid_formats:
            raise ValueError(f"Invalid format '{self.format}'. Must be one of: {valid_formats}")
    
    def load(self, path_or_name: str) -> List[TextSample]:
        """
        Load dataset from path or HuggingFace name.
        
        Args:
            path_or_name: File path or HuggingFace dataset name
            
        Returns:
            List of TextSample objects
        """
        loader_map = {
            "jsonl": self._load_jsonl,
            "txt": self._load_txt,
            "csv": self._load_csv,
            "json": self._load_json,
            "hf": self._load_huggingface,
        }
        
        samples = loader_map[self.format](path_or_name)
        
        # Limit samples if specified
        if self.max_samples and len(samples) > self.max_samples:
            random.seed(42)
            samples = random.sample(samples, self.max_samples)
            
        return samples
    
    def _load_jsonl(self, path: str) -> List[TextSample]:
        """Load JSONL format (one JSON object per line)."""
        samples = []
        path = Path(path)
        
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        
        with open(path, 'r', encoding=self.encoding) as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                    
                try:
                    data = json.loads(line)
                    text = data.get(self.text_field, "")
                    
                    if isinstance(text, list):
                        text = " ".join(str(t) for t in text)
                    
                    if text:
                        # Store all fields except text as metadata
                        metadata = {k: v for k, v in data.items() if k != self.text_field}
                        samples.append(TextSample(text=text, metadata=metadata or None))
                        
                except json.JSONDecodeError as e:
                    print(f"Warning: Invalid JSON on line {line_num}: {e}")
                    continue
        
        return samples
    
    def _load_txt(self, path: str) -> List[TextSample]:
        """Load plain text format (line by line)."""
        samples = []
        path = Path(path)
        
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        
        with open(path, 'r', encoding=self.encoding) as f:
            for line in f:
                line = line.strip()
                if line:  # Skip empty lines
                    samples.append(TextSample(text=line))
        
        return samples
    
    def _load_csv(self, path: str) -> List[TextSample]:
        """Load CSV format."""
        samples = []
        path = Path(path)
        
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        
        with open(path, 'r', encoding=self.encoding, newline='') as f:
            reader = csv.DictReader(f)
            
            if self.text_field not in reader.fieldnames:
                raise ValueError(
                    f"Text field '{self.text_field}' not found in CSV. "
                    f"Available columns: {reader.fieldnames}"
                )
            
            for row in reader:
                text = row.get(self.text_field, "")
                if text:
                    metadata = {k: v for k, v in row.items() if k != self.text_field}
                    samples.append(TextSample(text=text, metadata=metadata or None))
        
        return samples
    
    def _load_json(self, path: str) -> List[TextSample]:
        """Load JSON format (array of objects or {'data': [...]})."""
        samples = []
        path = Path(path)
        
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        
        with open(path, 'r', encoding=self.encoding) as f:
            data = json.load(f)
        
        # Handle both array format and {'data': [...]} format
        if isinstance(data, dict):
            if 'data' in data:
                items = data['data']
            elif self.text_field in data:
                # Single object with text field
                text = data[self.text_field]
                return [TextSample(text=text)]
            else:
                raise ValueError(f"JSON must contain 'data' array or '{self.text_field}' field")
        elif isinstance(data, list):
            items = data
        else:
            raise ValueError("JSON must be an object or array")
        
        for item in items:
            if isinstance(item, dict):
                text = item.get(self.text_field, "")
                
                if isinstance(text, list):
                    text = " ".join(str(t) for t in text)
                
                if text:
                    metadata = {k: v for k, v in item.items() if k != self.text_field}
                    samples.append(TextSample(text=text, metadata=metadata or None))
            elif isinstance(item, str):
                samples.append(TextSample(text=item))
        
        return samples
    
    def _load_huggingface(self, dataset_name: str) -> List[TextSample]:
        """
        Load dataset from HuggingFace Hub.
        
        Requires: pip install datasets
        
        Args:
            dataset_name: HuggingFace dataset name (e.g., 'wikitext', 'imdb')
        """
        try:
            from datasets import load_dataset
        except ImportError:
            raise ImportError(
                "HuggingFace datasets library required. Install with: pip install datasets"
            )
        
        # Try to load the dataset (this will download if needed)
        try:
            dataset = load_dataset(dataset_name, split="train")
        except Exception as e:
            raise ValueError(f"Failed to load dataset '{dataset_name}': {e}")
        
        samples = []
        
        # Determine how to extract text
        if self.text_field in dataset.column_names:
            for item in dataset:
                text = item[self.text_field]
                if text:
                    metadata = {k: v for k, v in item.items() if k != self.text_field}
                    samples.append(TextSample(text=str(text), metadata=metadata or None))
        else:
            # Try to find a text-like column
            text_columns = [c for c in dataset.column_names if 
                          'text' in c.lower() or 'content' in c.lower()]
            
            if text_columns:
                text_col = text_columns[0]
                for item in dataset:
                    text = item[text_col]
                    if text:
                        samples.append(TextSample(text=str(text)))
            else:
                # Use first string column as fallback
                for item in dataset:
                    for col in dataset.column_names:
                        if isinstance(item[col], str) and item[col].strip():
                            samples.append(TextSample(text=item[col]))
                            break
        
        return samples


class TextDataset(Dataset):
    """
    PyTorch Dataset for text data with tokenization.
    
    Handles tokenization on-the-fly or pre-tokenized data.
    Supports causal language modeling (CLM) training.
    
    Example:
        >>> dataset = TextDataset(samples, tokenizer, max_length=512)
        >>> dataloader = DataLoader(dataset, batch_size=8, collate_fn=dataset.collate_fn)
    """
    
    def __init__(
        self,
        samples: List[TextSample],
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 512,
        truncation: bool = True,
        cache_tokenization: bool = True,
    ):
        """
        Initialize text dataset.
        
        Args:
            samples: List of TextSample objects
            tokenizer: HuggingFace tokenizer instance
            max_length: Maximum sequence length
            truncation: Whether to truncate long sequences
            cache_tokenization: Cache tokenized outputs (uses more memory but faster)
        """
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.truncation = truncation
        self.cache_tokenization = cache_tokenization
        
        # Tokenization cache
        self._cache: Optional[List[Dict[str, torch.Tensor]]] = None
        
        if cache_tokenization:
            self._tokenize_all()
    
    def _tokenize_all(self) -> None:
        """Pre-tokenize all samples and cache results."""
        print(f"Tokenizing {len(self.samples)} samples...")
        self._cache = []
        
        for i, sample in enumerate(self.samples):
            if (i + 1) % 10000 == 0:
                print(f"  Tokenized {i + 1}/{len(self.samples)} samples")
            
            encoded = self.tokenizer(
                sample.text,
                max_length=self.max_length,
                truncation=self.truncation,
                padding=False,  # We'll pad later in collate
                return_tensors=None,
            )
            
            input_ids = encoded["input_ids"]
            
            # Ensure we have content after tokenization
            if len(input_ids) > 1:  # At least something beyond special tokens
                self._cache.append({
                    "input_ids": input_ids,
                    "attention_mask": encoded["attention_mask"],
                })
        
        print(f"Tokenization complete. Cached {len(self._cache)} samples.")
    
    def __len__(self) -> int:
        """Return number of samples."""
        if self._cache is not None:
            return len(self._cache)
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get tokenized sample by index."""
        if self._cache is not None:
            cached = self._cache[idx]
            return {
                "input_ids": torch.tensor(cached["input_ids"], dtype=torch.long),
                "attention_mask": torch.tensor(cached["attention_mask"], dtype=torch.long),
            }
        
        # On-the-fly tokenization
        sample = self.samples[idx]
        encoded = self.tokenizer(
            sample.text,
            max_length=self.max_length,
            truncation=self.truncation,
            padding=False,
            return_tensors="pt",
        )
        
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
        }
    
    def collate_fn(self, batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """
        Collate function for dynamic padding.
        
        Pads sequences to the longest in batch for efficiency.
        Also creates labels for causal LM training (shifted input_ids).
        """
        input_ids = [item["input_ids"] for item in batch]
        attention_masks = [item["attention_mask"] for item in batch]
        
        # Find max length in this batch
        max_len = max(ids.shape[0] for ids in input_ids)
        
        # Pad to max length
        padded_input_ids = []
        padded_attention_masks = []
        pad_token_id = self.tokenizer.pad_token_id
        
        for ids, mask in zip(input_ids, attention_masks):
            padding_length = max_len - ids.shape[0]
            
            padded_ids = torch.cat([
                ids,
                torch.full((padding_length,), pad_token_id, dtype=torch.long)
            ])
            padded_mask = torch.cat([
                mask,
                torch.zeros(padding_length, dtype=torch.long)
            ])
            
            padded_input_ids.append(padded_ids)
            padded_attention_masks.append(padded_mask)
        
        # Stack into batch tensors
        input_ids = torch.stack(padded_input_ids)
        attention_mask = torch.stack(padded_attention_masks)
        
        # For causal language modeling, labels are input_ids shifted left
        # (we predict next token)
        labels = input_ids.clone()
        
        # Mask padding tokens in loss computation
        labels[attention_mask == 0] = -100
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def create_dataloaders(
    train_samples: List[TextSample],
    val_samples: Optional[List[TextSample]],
    tokenizer: PreTrainedTokenizerBase,
    batch_size: int = 8,
    max_length: int = 512,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> tuple:
    """
    Create training and validation dataloaders.
    
    Args:
        train_samples: Training samples
        val_samples: Validation samples (optional)
        tokenizer: Tokenizer instance
        batch_size: Batch size per GPU
        max_length: Maximum sequence length
        num_workers: Number of data loading workers
        pin_memory: Pin memory for faster GPU transfer
        
    Returns:
        Tuple of (train_dataloader, val_dataloader or None)
    """
    # Create datasets
    train_dataset = TextDataset(train_samples, tokenizer, max_length=max_length)
    
    val_dataset = None
    if val_samples:
        val_dataset = TextDataset(val_samples, tokenizer, max_length=max_length)
    
    # Create dataloaders
    train_sampler = RandomSampler(train_dataset)
    train_dataloader = DataLoader(
        train_dataset,
        sampler=train_sampler,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=train_dataset.collate_fn,
    )
    
    val_dataloader = None
    if val_dataset:
        val_sampler = SequentialSampler(val_dataset)
        val_dataloader = DataLoader(
            val_dataset,
            sampler=val_sampler,
            batch_size=batch_size * 2,  # Larger batch for validation (no grad)
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=val_dataset.collate_fn,
        )
    
    return train_dataloader, val_dataloader


def split_dataset(
    samples: List[TextSample],
    validation_split: float = 0.1,
    seed: int = 42,
) -> tuple:
    """
    Split dataset into train and validation sets.
    
    Args:
        samples: List of all samples
        validation_split: Fraction of data for validation (0-1)
        seed: Random seed for reproducible splitting
        
    Returns:
        Tuple of (train_samples, val_samples)
    """
    random.seed(seed)
    
    n_val = int(len(samples) * validation_split)
    shuffled = samples.copy()
    random.shuffle(shuffled)
    
    val_samples = shuffled[:n_val]
    train_samples = shuffled[n_val:]
    
    print(f"Dataset split: {len(train_samples)} train, {len(val_samples)} validation")
    
    return train_samples, val_samples


def prepare_data(
    data_config: DataConfig,
    tokenizer: PreTrainedTokenizerBase,
    batch_size: int = 8,
    num_workers: int = 4,
    seed: int = 42,
) -> tuple:
    """
    Complete data preparation pipeline.
    
    Loads data, splits into train/val, creates dataloaders.
    
    Args:
        data_config: DataConfig instance
        tokenizer: Tokenizer instance
        batch_size: Batch size
        num_workers: Data loading workers
        seed: Random seed
        
    Returns:
        Tuple of (train_dataloader, val_dataloader)
    """
    # Load dataset
    loader = DatasetLoader(
        format=data_config.dataset_format,
        text_field=data_config.text_field,
    )
    
    samples = loader.load(data_config.dataset_path)
    print(f"Loaded {len(samples)} samples from {data_config.dataset_path}")
    
    # Handle validation split
    if data_config.validation_file:
        # Separate validation file
        val_loader = DatasetLoader(
            format=data_config.dataset_format,
            text_field=data_config.text_field,
        )
        val_samples = val_loader.load(data_config.validation_file)
        train_samples = samples
    else:
        # Split dataset
        train_samples, val_samples = split_dataset(
            samples,
            validation_split=data_config.validation_split,
            seed=seed,
        )
    
    # Create dataloaders
    train_dataloader, val_dataloader = create_dataloaders(
        train_samples=train_samples,
        val_samples=val_samples,
        tokenizer=tokenizer,
        batch_size=batch_size,
        max_length=data_config.max_seq_length,
        num_workers=num_workers,
    )
    
    return train_dataloader, val_dataloader
