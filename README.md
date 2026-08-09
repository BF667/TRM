# TRM (Train from Scratch) 🚀

**Simple. Powerful. No Stress.**

TRM is a Python package that makes training Large Language Models (LLMs) from scratch incredibly easy. Whether you want to train a tiny model on your laptop or a GPT-2 sized model on a GPU cluster, TRM has you covered.

## ✨ Features

- **🎯 Train from Scratch** - Initialize and train your own LLM from random weights
- **📚 Multiple Model Sizes** - From tiny (64 dim) to large (GPT-2 XL, LLaMA-style)
- **📊 Custom Datasets** - Support for JSONL, TXT, CSV, JSON, and HuggingFace datasets
- **⚡ Mixed Precision** - FP16/BF16 training for 2-3x speedup
- **💾 Memory Efficient** - Gradient checkpointing for large models on limited GPUs
- **🔄 Flexible Configs** - YAML/JSON configuration with sensible presets
- **📈 Logging Built-in** - Weights & Biases / TensorBoard integration
- **🖥️ Easy CLI** - Simple command-line interface for quick experiments

## 📦 Installation

```bash
# Basic installation
pip install -e .

# With all optional dependencies
pip install -e ".[all]"

# Or just the essentials + HuggingFace datasets
pip install -e ".[hf]"
```

### Requirements

- Python 3.9+
- PyTorch >= 2.0.0
- Transformers >= 4.35.0
- PyYAML, NumPy

## 🚀 Quick Start

### Option 1: CLI (Fastest)

```bash
# Initialize a new project
trm init my_project --preset mini

# Train with default settings
trm train --model mini --data data/train.jsonl --epochs 3

# Train with mixed precision (GPU)
trm train --model gpt2-small --data corpus.jsonl --fp16 --batch-size 16

# Generate text from trained model
trm generate --checkpoint ./output/final --prompt "Once upon a time"
```

### Option 2: Python API

```python
from trm import EasyTrainer

# Create trainer with preset model
trainer = EasyTrainer(
    model_size="mini",        # 'tiny', 'mini', 'gpt2-small', etc.
    dataset="my_data.jsonl",   # Your dataset path
    epochs=3,
    batch_size=8,
)

# Train!
results = trainer.train()

# Generate text
texts = trainer.generate("The future of AI", max_length=100)
print(texts[0])
```

### Option 3: Full Configuration

```python
from trm import Trainer, TRMConfig
from trm.config import ModelConfig, TrainingConfig, DataConfig

# Load or create config
config = TRMConfig(
    model=ModelConfig.from_preset("gpt2-small"),
    training=TrainingConfig(
        epochs=10,
        batch_size=16,
        learning_rate=3e-4,
        fp16=True,
        gradient_checkpointing=True,
    ),
    data=DataConfig(
        dataset_path="data/train.jsonl",
        max_seq_length=512,
    ),
)

# Save config for reproducibility
config.save_yaml("my_config.yaml")

# Train
trainer = Trainer(config)
results = trainer.train()
```

## 📁 Dataset Formats

TRM supports multiple dataset formats:

### JSONL (Recommended)

One JSON object per line:

```jsonl
{"text": "Your training text here..."}
{"text": "Another sample..."}
{"text": "More data..."}
```

### TXT

Plain text, one sample per line:

```
First sentence here.
Second sentence here.
Third sentence here.
```

### CSV

With header row:

```csv
content
Your training text here.
Another sample.
```

Use `--text-field content` to specify column name.

### JSON

Array format:

```json
{
  "data": [
    {"sentence": "Sample one."},
    {"sentence": "Sample two."}
  ]
}
```

## 🏗️ Model Presets

| Preset | Hidden Size | Layers | Heads | Parameters | Use Case |
|--------|-------------|--------|-------|------------|----------|
| `tiny` | 64 | 2 | 2 | ~50K | Testing, debugging |
| `mini` | 128 | 4 | 4 | ~500K | Quick experiments |
| `gpt2-small` | 768 | 12 | 12 | ~124M | Standard training |
| `gpt2-medium` | 1024 | 24 | 16 | ~355M | More capacity |
| `gpt2-large` | 1280 | 36 | 20 | ~774M | Serious training |
| `gpt2-xl` | 1600 | 48 | 25 | ~1.5B | Large scale |
| `llama-7b` | 4096 | 32 | 32 | ~7B | Production |

## ⚙️ Configuration Reference

### Training Options

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `epochs` | int | 3 | Number of training epochs |
| `batch_size` | int | 8 | Batch size per GPU |
| `learning_rate` | float | 5e-5 | Peak learning rate |
| `fp16` | bool | False | Enable FP16 mixed precision |
| `bf16` | bool | False | Enable BF16 mixed precision |
| `gradient_checkpointing` | bool | False | Trade compute for memory |
| `gradient_accumulation_steps` | int | 1 | Effective batch size multiplier |
| `warmup_ratio` | float | 0.06 | Fraction of steps for warmup |
| `lr_scheduler_type` | str | cosine | LR schedule type |
| `max_grad_norm` | float | 1.0 | Gradient clipping threshold |
| `weight_decay` | float | 0.01 | AdamW weight decay |

### Data Options

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `dataset_path` | str | required | Path to dataset |
| `dataset_format` | str | jsonl | Format: jsonl/txt/csv/json/hf |
| `text_field` | str | text | Field containing text |
| `max_seq_length` | int | 512 | Maximum sequence length |
| `validation_split` | float | 0.1 | Fraction for validation |
| `validation_file` | str | None | Separate validation set |

## 💡 Tips & Best Practices

### For Beginners

1. **Start small**: Use `tiny` or `mini` models to verify your setup
2. **Use sample data**: Test with 50-100 samples first
3. **Monitor loss**: Should decrease steadily each epoch
4. **Check GPU usage**: Run `trm info --gpu` to verify CUDA works

### Memory Issues?

- Enable gradient checkpointing: `--gradient-checkpointing`
- Reduce batch size: `--batch-size 2` or `--batch-size 4`
- Enable mixed precision: `--fp16` or `--bf16`
- Use smaller sequences: `--max-length 256`
- Increase gradient accumulation to compensate: `--gradient-accumulation-steps 8`

### Speed Up Training

1. **Mixed precision**: `--fp16` gives 2-3x speedup on modern GPUs
2. **Multiple workers**: `--workers 8` for faster data loading
3. **Pin memory**: Enabled by default for faster CPU→GPU transfer
4. **Larger batches**: If memory allows, increase batch size

### Learning Rate Guide

| Scenario | Recommended LR |
|----------|---------------|
| Fine-tuning pretrained | 1e-5 to 5e-5 |
| Training from scratch (small) | 1e-4 to 3e-4 |
| Training from scratch (large) | 3e-4 to 1e-3 |
| Custom optimizer (Adafactor) | 1e-3 to 1e-2 |

## 📂 Project Structure

After running `trm init`, you'll get:

```
my_project/
├── data/              # Your training data
├── configs/
│   └── config.yaml    # Training configuration
├── output/            # Saved checkpoints
│   ├── final/         # Final model
│   ├── best/          # Best validation loss
│   └── checkpoint-*   # Epoch checkpoints
├── logs/              # Training logs
└── README.md          # Project documentation
```

## 🔧 Advanced Usage

### Custom Model Architecture

```python
from trm import ModelConfig, ModelFactory

# Define custom architecture
config = ModelConfig(
    model_type="gpt2",
    hidden_size=512,
    num_hidden_layers=8,
    num_attention_heads=8,
    intermediate_size=2048,
    max_position_embeddings=1024,
)

factory = ModelFactory(config)
model, tokenizer = factory.create_model_and_tokenizer()
```

### Resume Training

```bash
# Via CLI
trm train --config config.yaml --resume ./output/checkpoint-epoch-2

# Via Python
trainer = Trainer(config)
results = trainer.train(resume_from_checkpoint="./output/checkpoint-epoch-2")
```

### Weights & Biases Logging

```python
training_config = TrainingConfig(
    use_wandb=True,
    wandb_project="my-llm-project",
    run_name="experiment-1",
)
```

Then run:

```bash
wandb login
trm train --config config.yaml --wandb
```

### Using HuggingFace Datasets

```python
from trm import DatasetLoader

# Load from HuggingFace Hub
loader = DatasetLoader(format="hf", text_field="text")
samples = loader.load("wikitext")  # Any HF dataset name
```

## 🧪 Examples

Check the `examples/` directory for complete runnable examples:

1. **[01_quick_start.py](examples/01_quick_start.py)** - Minimal working example
2. **[02_custom_dataset.py](examples/02_custom_dataset.py)** - Different data formats
3. **[03_advanced_training.py](examples/03_advanced_training.py)** - Mixed precision & optimization

Run them:

```bash
cd examples/
python 01_quick_start.py
python 02_custom_dataset.py
python 03_advanced_training.py
```

## 🐛 Troubleshooting

### "CUDA out of memory"

Solutions in order:
1. Add `--gradient-checkpointing`
2. Reduce `--batch-size` to 2 or 4
3. Add `--fp16` or `--bf16`
4. Reduce `--max-length` to 256 or 128
5. Increase `--gradient-accumulation-steps` to maintain effective batch size

### Loss is NaN/not decreasing

- Check learning rate (try lower: 1e-5)
- Verify data is properly tokenized
- Ensure no empty samples in dataset
- Try different random seed

### Slow training on CPU

- Use `tiny` or `mini` model only
- Set `--batch-size 1`
- Reduce dataset size for testing
- Consider using Google Colab free tier

## 📄 License

MIT License - feel free to use commercially!

## 🤝 Contributing

Contributions are welcome! Please read our contributing guidelines before submitting PRs.

## 🙏 Acknowledgments

- [HuggingFace Transformers](https://github.com/huggingface/transformers) - The backbone of this package
- [PyTorch](https://pytorch.org/) - Deep learning framework
- All open-source contributors making AI accessible!

---

**Made with ❤️ by the TRM Team**

*Train from Scratch. No Stress. Just Results.* 🚀
