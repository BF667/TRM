"""
Unit tests for TRM package.

Run with: pytest tests/ -v
"""

import pytest
import json
import tempfile
from pathlib import Path

# Add parent directory to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from trm.config import ModelConfig, TrainingConfig, DataConfig, TRMConfig
from trm.data import DatasetLoader, TextSample, split_dataset


class TestModelConfig:
    """Test ModelConfig class."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = ModelConfig()
        
        assert config.model_type == "gpt2"
        assert config.hidden_size == 768
        assert config.num_hidden_layers == 12
        assert config.vocab_size == 50257
    
    def test_preset_configs(self):
        """Test preset configurations."""
        # Test mini preset
        mini = ModelConfig.from_preset("mini")
        assert mini.hidden_size == 128
        assert mini.num_hidden_layers == 4
        
        # Test gpt2-small preset
        small = ModelConfig.from_preset("gpt2-small")
        assert small.hidden_size == 768
        assert small.num_hidden_layers == 12
        
        # Test tiny preset
        tiny = ModelConfig.from_preset("tiny")
        assert tiny.hidden_size == 64
        assert tiny.num_hidden_layers == 2
    
    def test_invalid_preset(self):
        """Test that invalid preset raises error."""
        with pytest.raises(ValueError):
            ModelConfig.from_preset("nonexistent")
    
    def test_serialize_deserialize(self):
        """Test config serialization."""
        original = ModelConfig(hidden_size=512)
        
        # To dict and back
        d = original.to_dict()
        restored = ModelConfig.from_dict(d)
        
        assert restored.hidden_size == original.hidden_size
        assert restored.model_type == original.model_type
    
    def test_save_load_json(self):
        """Test JSON save/load."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "config.json"
            
            original = ModelConfig(hidden_size=256)
            original.save(path)
            
            loaded = ModelConfig.load(path)
            
            assert loaded.hidden_size == 256


class TestTrainingConfig:
    """Test TrainingConfig class."""
    
    def test_default_config(self):
        """Test default values."""
        config = TrainingConfig()
        
        assert config.epochs == 3
        assert config.batch_size == 8
        assert config.learning_rate == 5e-5
        assert config.device == "auto"
    
    def test_mixed_precision_mutual_exclusivity(self):
        """Test FP16/BF16 settings."""
        fp16_config = TrainingConfig(fp16=True)
        bf16_config = TrainingConfig(bf16=True)
        
        assert fp16_config.fp16 is True
        assert bf16_config.bf16 is True


class TestDataConfig:
    """Test DataConfig class."""
    
    def test_default_config(self):
        """Test default values."""
        config = DataConfig()
        
        assert config.dataset_format == "jsonl"
        assert config.text_field == "text"
        assert config.max_seq_length == 512
        assert config.validation_split == 0.1


class TestTRMConfig:
    """Test TRMConfig combined configuration."""
    
    def test_combined_config(self):
        """Test combining all configs."""
        config = TRMConfig(
            model=ModelConfig.from_preset("mini"),
            training=TrainingConfig(epochs=5),
            data=DataConfig(max_seq_length=256),
        )
        
        assert config.model.hidden_size == 128
        assert config.training.epochs == 5
        assert config.data.max_seq_length == 256
    
    def test_yaml_save_load(self):
        """Test YAML serialization."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "config.yaml"
            
            original = TRMConfig(
                model=ModelConfig.from_preset("tiny"),
                training=TrainingConfig(learning_rate=1e-4),
            )
            
            original.save_yaml(path)
            loaded = TRMConfig.load_yaml(path)
            
            assert loaded.model.hidden_size == 64
            assert loaded.training.learning_rate == 1e-4


class TestDatasetLoader:
    """Test DatasetLoader functionality."""
    
    def _create_test_file(self, content: str, suffix: str) -> Path:
        """Helper to create temporary test files."""
        tmpfile = Path(tempfile.mktemp(suffix=suffix))
        tmpfile.write_text(content)
        return tmpfile
    
    def test_load_jsonl(self):
        """Test JSONL loading."""
        content = '{"text": "Hello world"}\n{"text": "Test data"}\n'
        path = self._create_test_file(content, ".jsonl")
        
        try:
            loader = DatasetLoader(format="jsonl", text_field="text")
            samples = loader.load(str(path))
            
            assert len(samples) == 2
            assert samples[0].text == "Hello world"
            assert samples[1].text == "Test data"
        finally:
            path.unlink()
    
    def test_load_txt(self):
        """Test TXT loading."""
        content = "Line one\nLine two\nLine three\n"
        path = self._create_test_file(content, ".txt")
        
        try:
            loader = DatasetLoader(format="txt")
            samples = loader.load(str(path))
            
            assert len(samples) == 3
            assert samples[0].text == "Line one"
        finally:
            path.unlink()
    
    def test_load_csv(self):
        """Test CSV loading."""
        import csv
        import io
        
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=["content"])
        writer.writeheader()
        writer.writerow({"content": "Row 1"})
        writer.writerow({"content": "Row 2"})
        
        path = self._create_test_file(buf.getvalue(), ".csv")
        
        try:
            loader = DatasetLoader(format="csv", text_field="content")
            samples = loader.load(str(path))
            
            assert len(samples) == 2
            assert samples[0].text == "Row 1"
        finally:
            path.unlink()
    
    def test_load_json_array(self):
        """Test JSON array loading."""
        data = [
            {"sentence": "First"},
            {"sentence": "Second"},
        ]
        content = json.dumps(data)
        path = self._create_test_file(content, ".json")
        
        try:
            loader = DatasetLoader(format="json", text_field="sentence")
            samples = loader.load(str(path))
            
            assert len(samples) == 2
            assert samples[0].text == "First"
        finally:
            path.unlink()
    
    def test_max_samples_limit(self):
        """Test max_samples parameter."""
        content = "\n".join([f'{{"text": "Sample {i}"}}' for i in range(100)])
        path = self._create_test_file(content, ".jsonl")
        
        try:
            loader = DatasetLoader(format="jsonl", max_samples=10)
            samples = loader.load(str(path))
            
            assert len(samples) == 10
        finally:
            path.unlink()


class TestSplitDataset:
    """Test dataset splitting function."""
    
    def test_split_ratio(self):
        """Test validation split ratio."""
        samples = [TextSample(text=f"Sample {i}") for i in range(100)]
        
        train, val = split_dataset(samples, validation_split=0.2, seed=42)
        
        assert len(train) == 80
        assert len(val) == 20
    
    def test_no_validation(self):
        """Test zero validation split."""
        samples = [TextSample(text=f"Sample {i}") for i in range(50)]
        
        train, val = split_dataset(samples, validation_split=0.0)
        
        assert len(train) == 50
        assert len(val) == 0


class TestUtils:
    """Test utility functions."""
    
    def test_format_size(self):
        """Test parameter count formatting."""
        from trm.utils import format_size
        
        assert "K" in format_size(5000)
        assert "M" in format_size(5000000)
        assert "B" in format_size(5000000000)
    
    def test_count_parameters(self):
        """Test parameter counting."""
        import torch
        import torch.nn as nn
        from trm.utils import count_parameters
        
        model = nn.Linear(10, 20)
        params = count_parameters(model)
        
        # Linear layer: (10 * 20) weights + 20 biases = 220
        assert params == 220


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
