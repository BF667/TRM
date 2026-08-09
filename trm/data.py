"""
Data Processing Module for TRM

Handles loading and preprocessing of custom datasets for LLM training.
Supports multiple formats: JSONL, TXT, CSV, JSON, and HuggingFace datasets.

HuggingFace Dataset Examples:
    >>> # Load from HuggingFace Hub (with config/subset)
    >>> loader = DatasetLoader(format="hf", text_field="text")
    >>> samples = loader.load("HuggingFaceFW/fineweb-edu", hf_config="CC-MAIN-2013-20")
    
    >>> # Or use the helper function
    >>> samples = load_hf_dataset("HuggingFaceFW/fineweb-edu", "CC-MAIN-2013-20")
    
    >>> # Load full dataset without config
    >>> samples = load_hf_dataset("wikitext", "wikitext-2-raw-v1")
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
        - HuggingFace: Dataset name from HuggingFace Hub (with optional config)
    
    Example:
        >>> # Local files
        >>> loader = DatasetLoader(format="jsonl", text_field="content")
        >>> samples = loader.load("my_data.jsonl")
        
        >>> # HuggingFace dataset with config
        >>> loader = DatasetLoader(format="hf", text_field="text")
        >>> samples = loader.load("HuggingFaceFW/fineweb-edu", hf_config="CC-MAIN-2013-20")
        >>> print(f"Loaded {len(samples)} samples")
    """
    
    def __init__(
        self,
        format: str = "jsonl",
        text_field: str = "text",
        encoding: str = "utf-8",
        max_samples: Optional[int] = None,
        hf_config: Optional[str] = None,
        hf_split: str = "train",
        streaming: bool = False,
        trust_remote_code: bool = False,
    ):
        """
        Initialize dataset loader.
        
        Args:
            format: Dataset format ('jsonl', 'txt', 'csv', 'hf', 'json')
            text_field: Field name containing text data
            encoding: File encoding
            max_samples: Maximum number of samples to load (for debugging)
            hf_config: HuggingFace dataset config/subset name (e.g., 'CC-MAIN-2013-20')
            hf_split: Which split to load ('train', 'validation', 'test')
            streaming: Use streaming mode for large datasets (memory efficient)
            trust_remote_code: Trust remote code when loading HF datasets
        """
        self.format = format.lower()
        self.text_field = text_field
        self.encoding = encoding
        self.max_samples = max_samples
        self.hf_config = hf_config
        self.hf_split = hf_split
        self.streaming = streaming
        self.trust_remote_code = trust_remote_code
        
        # Validate format
        valid_formats = ["jsonl", "txt", "csv", "hf", "json"]
        if self.format not in valid_formats:
            raise ValueError(f"Invalid format '{self.format}'. Must be one of: {valid_formats}")
    
    def load(
        self, 
        path_or_name: str, 
        hf_config: Optional[str] = None,
        max_samples: Optional[int] = None,
    ) -> List[TextSample]:
        """
        Load dataset from path or HuggingFace name.
        
        Args:
            path_or_name: File path or HuggingFace dataset name
            hf_config: Override HF config for this specific load call
            max_samples: Override max_samples for this specific load call
            
        Returns:
            List of TextSample objects
        """
        # Use provided values or fall back to instance defaults
        effective_hf_config = hf_config or self.hf_config
        effective_max_samples = max_samples or self.max_samples
        
        loader_map = {
            "jsonl": self._load_jsonl,
            "txt": self._load_txt,
            "csv": self._load_csv,
            "json": self._load_json,
            "hf": lambda x: self._load_huggingface(x, effective_hf_config),
        }
        
        samples = loader_map[self.format](path_or_name)
        
        # Limit samples if specified
        if effective_max_samples and len(samples) > effective_max_samples:
            random.seed(42)
            samples = random.sample(samples, effective_max_samples)
            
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
    
    def _load_huggingface(
        self, 
        dataset_name: str, 
        hf_config: Optional[str] = None,
    ) -> List[TextSample]:
        """
        Load dataset from HuggingFace Hub with full configuration support.
        
        Requires: pip install datasets
        
        Args:
            dataset_name: HuggingFace dataset name (e.g., 'wikitext', 'imdb', 'HuggingFaceFW/fineweb-edu')
            hf_config: Dataset config/subset name (e.g., 'CC-MAIN-2013-20', 'wikitext-2-raw-v1')
        
        Returns:
            List of TextSample objects
            
        Examples:
            >>> # Load fineweb-edu with specific time range
            >>> loader = DatasetLoader(format="hf", text_field="text")
            >>> samples = loader._load_huggingface("HuggingFaceFW/fineweb-edu", "CC-MAIN-2013-20")
            
            >>> # Load wikitext
            >>> samples = loader._load_huggingface("wikitext", "wikitext-2-raw-v1")
            
            >>> # Load simple dataset without config
            >>> samples = loader._load_huggingface("imdb")
        """
        try:
            from datasets import load_dataset
        except ImportError:
            raise ImportError(
                "HuggingFace datasets library required. Install with: pip install datasets"
            )
        
        print(f"Loading HuggingFace dataset: {dataset_name}", end="")
        if hf_config:
            print(f" (config: {hf_config})", end="")
        print(f"...")
        
        # Build load arguments
        load_kwargs = {
            "split": self.hf_split,
            "trust_remote_code": self.trust_remote_code,
            "streaming": self.streaming,
        }
        
        # Add config if provided
        if hf_config:
            load_kwargs["name"] = hf_config
        
        # Try to load the dataset (this will download if needed)
        try:
            dataset = load_dataset(dataset_name, **load_kwargs)
        except Exception as e:
            # Provide helpful error message
            error_msg = f"Failed to load dataset '{dataset_name}'"
            if hf_config:
                error_msg += f" with config '{hf_config}'"
            error_msg += f": {e}"
            
            # Suggest common fixes
            if "Config" in str(type(e).__name__) or "config" in str(e).lower():
                error_msg += f"\n\nTip: Check available configs with:\n"
                error_msg += f"  from datasets import get_dataset_config_names\n"
                error_msg += f"  get_dataset_config_names('{dataset_name}')"
            
            raise ValueError(error_msg)
        
        # Get info about loaded dataset
        try:
            num_samples = dataset.num_rows if hasattr(dataset, 'num_rows') else 'unknown'
            print(f"  Loaded {num_samples} samples")
            print(f"  Columns: {dataset.column_names}")
        except Exception:
            pass
        
        samples = []
        sample_count = 0
        
        # Determine how to extract text based on priority
        text_column = self._detect_text_column(dataset)
        
        if text_column is None:
            raise ValueError(
                f"Could not detect text column in dataset. "
                f"Available columns: {dataset.column_names}. "
                f"Please specify text_field explicitly."
            )
        
        print(f"  Using text column: '{text_column}'")
        
        # Extract samples
        for item in dataset:
            text = item[text_column]
            
            # Convert to string if needed
            if text is None:
                continue
            text = str(text).strip()
            
            if text:
                # Store all fields except text as metadata
                metadata = {
                    k: v for k, v in item.items() 
                    if k != text_column and v is not None
                }
                samples.append(TextSample(
                    text=text, 
                    metadata=metadata if metadata else None
                ))
            
            sample_count += 1
            
            # Progress logging for large datasets
            if not self.streaming and sample_count % 100000 == 0:
                print(f"  Processed {sample_count:,} samples...")
            
            # Limit if streaming with max_samples
            if self.max_samples and len(samples) >= self.max_samples:
                break
        
        print(f"  Total valid samples: {len(samples):,}")
        
        return samples
    
    def _detect_text_column(self, dataset) -> Optional[str]:
        """
        Detect the best text column in a HuggingFace dataset.
        
        Priority:
        1. User-specified text_field (if exists)
        2. Common text column names
        3. First string column with substantial content
        
        Args:
            dataset: HuggingFace dataset object
            
        Returns:
            Column name or None if not found
        """
        columns = dataset.column_names
        
        # Priority 1: User-specified field
        if self.text_field in columns:
            return self.text_field
        
        # Priority 2: Common text column names (ordered by preference)
        common_text_fields = [
            "text", "content", "sentence", "document", "article",
            "passage", "body", "description", "summary", "prompt",
            "response", "answer", "question", "input", "output",
            "instruction", "context", "story", "paragraph", "excerpt",
        ]
        
        for field in common_text_fields:
            if field in columns:
                return field
        
        # Priority 3: Find first string column with content
        # Sample a few items to check
        sample_checked = 0
        for item in dataset:
            for col in columns:
                value = item.get(col)
                if isinstance(value, str) and len(value.strip()) > 10:  # Substantial text
                    return col
            sample_checked += 1
            if sample_checked >= 100:  # Only check first 100 items
                break
        
        # Priority 4: Any string column
        for col in columns:
            # Try to infer type from dataset info
            if hasattr(dataset, 'features') and col in dataset.features:
                feature_type = type(dataset.features[col]).__name__
                if 'Value' in feature_type or 'String' in feature_type:
                    return col
        
        return None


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
        hf_config=getattr(data_config, 'hf_config', None),
        streaming=getattr(data_config, 'streaming', False),
    )
    
    # Handle HuggingFace datasets with potential config
    load_args = [data_config.dataset_path]
    if hasattr(data_config, 'hf_config') and data_config.hf_config:
        samples = loader.load(data_config.dataset_path, hf_config=data_config.hf_config)
    else:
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


# =============================================================================
# HELPER FUNCTIONS - Easy HuggingFace Dataset Loading
# =============================================================================

def load_hf_dataset(
    dataset_name: str,
    config: Optional[str] = None,
    split: str = "train",
    text_field: str = "text",
    max_samples: Optional[int] = None,
    streaming: bool = False,
) -> List[TextSample]:
    """
    Easy-to-use helper for loading HuggingFace datasets.
    
    This is a convenience wrapper that mimics the HuggingFace load_dataset API.
    
    Args:
        dataset_name: Dataset name (e.g., 'HuggingFaceFW/fineweb-edu', 'wikitext')
        config: Dataset config/subset (e.g., 'CC-MAIN-2013-20', 'wikitext-2-raw-v1')
        split: Which split to load ('train', 'validation', 'test')
        text_field: Field containing text data (auto-detected if not found)
        max_samples: Maximum samples to load (for testing/debugging)
        streaming: Use streaming mode for large datasets
        
    Returns:
        List of TextSample objects
        
    Examples:
        >>> # Load fineweb-edu with specific time range
        >>> samples = load_hf_dataset(
        ...     "HuggingFaceFW/fineweb-edu",
        ...     config="CC-MAIN-2013-20",
        ...     max_samples=1000  # Just 1K samples for testing
        ... )
        
        >>> # Load wikitext
        >>> samples = load_hf_dataset("wikitext", config="wikitext-2-raw-v1")
        
        >>> # Load IMDB (no config needed)
        >>> samples = load_hf_dataset("imdb")
        
        >>> # Streaming for large datasets (memory efficient)
        >>> samples = load_hf_dataset(
        ...     "HuggingFaceFW/fineweb-edu",
        ...     config="CC-MAIN-2023-50",
        ...     streaming=True,
        ...     max_samples=50000
        ... )
    """
    loader = DatasetLoader(
        format="hf",
        text_field=text_field,
        hf_config=config,
        hf_split=split,
        max_samples=max_samples,
        streaming=streaming,
    )
    
    return loader.load(dataset_name)


def get_hf_dataset_configs(dataset_name: str) -> List[str]:
    """
    Get available configs/subsets for a HuggingFace dataset.
    
    Args:
        dataset_name: Name of the dataset on HuggingFace Hub
        
    Returns:
        List of available config names
        
    Example:
        >>> configs = get_hf_dataset_configs("HuggingFaceFW/fineweb-edu")
        >>> print(f"Available configs: {configs[:5]}...")  # Show first 5
    """
    try:
        from datasets import get_dataset_config_names
        return get_dataset_config_names(dataset_name)
    except ImportError:
        raise ImportError(
            "HuggingFace datasets library required. Install with: pip install datasets"
        )


def list_available_columns(
    dataset_name: str,
    config: Optional[str] = None,
    split: str = "train",
) -> List[str]:
    """
    List available columns in a HuggingFace dataset without loading all data.
    
    Useful for determining which column contains your text data.
    
    Args:
        dataset_name: Name of the dataset
        config: Dataset config (optional)
        split: Split to inspect
        
    Returns:
        List of column names
        
    Example:
        >>> columns = list_available_columns("HuggingFaceFW/fineweb-edu", "CC-MAIN-2013-20")
        >>> print(f"Columns: {columns}")
    """
    try:
        from datasets import load_dataset
        
        kwargs = {"split": split, "trust_remote_code": True}
        if config:
            kwargs["name"] = config
            
        # Only download first few rows to get columns
        ds = load_dataset(dataset_name, **kwargs)
        
        if hasattr(ds, 'column_names'):
            return ds.column_names
        elif hasattr(ds, 'features'):
            return list(ds.features.keys())
        else:
            return []
            
    except Exception as e:
        raise ValueError(f"Failed to inspect dataset '{dataset_name}': {e}")
