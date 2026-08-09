"""
Training Engine for TRM

Core training loop with support for:
- Causal language modeling (CLM)
- Mixed precision training (FP16/BF16)
- Gradient checkpointing
- Gradient accumulation
- Learning rate scheduling
- Distributed training (DDP)
- Logging and checkpointing
"""

import os
import time
import json
import math
from pathlib import Path
from typing import Optional, Dict, Any, Callable, Union, List, Tuple
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast

from transformers import (
    PreTrainedModel,
    PreTrainedTokenizerBase,
    get_linear_schedule_with_warmup,
    get_cosine_schedule_with_warmup,
    get_constant_schedule_with_warmup,
)

from trm.config import ModelConfig, TrainingConfig, DataConfig, TRMConfig
from trm.data import DatasetLoader, TextDataset, prepare_data, split_dataset
from trm.model import (
    ModelFactory,
    save_model_checkpoint,
    count_parameters,
    format_size,
    print_model_summary,
)


class Trainer:
    """
    Main trainer class for LLM training from scratch.
    
    Provides a simple, high-level API for training language models
    with sensible defaults and extensive customization options.
    
    Example:
        >>> config = TRMConfig.load_yaml("config.yaml")
        >>> trainer = Trainer(config)
        >>> trainer.train()
        
        # Or use programmatically:
        >>> model_config = ModelConfig.from_preset('gpt2-small')
        >>> train_config = TrainingConfig(epochs=3, batch_size=8)
        >>> trainer = Trainer(model_config=model_config, training_config=train_config)
        >>> trainer.train(dataset_path="my_data.jsonl")
    """
    
    def __init__(
        self,
        config: Optional[TRMConfig] = None,
        model_config: Optional[ModelConfig] = None,
        training_config: Optional[TrainingConfig] = None,
        data_config: Optional[DataConfig] = None,
    ):
        """
        Initialize trainer with configuration.
        
        Args:
            config: Complete TRMConfig (or use individual configs)
            model_config: Model architecture configuration
            training_config: Training hyperparameters
            data_config: Data processing configuration
        """
        if config is not None:
            self.config = config
            self.model_config = config.model
            self.training_config = config.training
            self.data_config = config.data
        else:
            self.model_config = model_config or ModelConfig()
            self.training_config = training_config or TrainingConfig()
            self.data_config = data_config or DataConfig()
        
        # Will be initialized during setup
        self.model: Optional[PreTrainedModel] = None
        self.tokenizer: Optional[PreTrainedTokenizerBase] = None
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self.scheduler: Optional[Any] = None
        self.scaler: Optional[GradScaler] = None
        
        # Training state
        self.global_step: int = 0
        self.current_epoch: int = 0
        self.best_loss: float = float("inf")
        self.training_history: List[Dict[str, float]] = []
        
        # Device
        self.device = self._get_device()
    
    def _get_device(self) -> torch.device:
        """Determine training device."""
        device_str = self.training_config.device
        
        if device_str == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device("mps")
            else:
                return torch.device("cpu")
        else:
            return torch.device(device_str)
    
    def setup(self) -> None:
        """
        Set up model, tokenizer, optimizer, and scheduler.
        
        Call this before train() or it will be called automatically.
        """
        print("\n" + "=" * 60)
        print("TRM - Train From Scratch")
        print("=" * 60 + "\n")
        
        # Set random seed
        self._set_seed(self.training_config.seed)
        
        # Create model and tokenizer
        factory = ModelFactory(self.model_config)
        self.model, self.tokenizer = factory.create_model_and_tokenizer()
        
        # Print model info
        print_model_summary(self.model)
        
        # Move to device
        self.model.to(self.device)
        
        # Enable gradient checkpointing if requested
        if self.training_config.gradient_checkpointing:
            if hasattr(self.model, "gradient_checkpointing_enable"):
                self.model.gradient_checkpointing_enable()
                print("Enabled gradient checkpointing")
        
        # Initialize scaler for mixed precision
        if self.training_config.fp16 or self.training_config.bf16:
            self.scaler = GradScaler()
            precision = "BF16" if self.training_config.bf16 else "FP16"
            print(f"Enabled {precision} mixed precision training")
        
        # Setup logging
        if self.training_config.use_wandb:
            self._setup_wandb()
    
    def _set_seed(self, seed: int) -> None:
        """Set random seed for reproducibility."""
        import numpy as np
        import random
        
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        random.seed(seed)
        
        # For reproducible convolution operations
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    def _setup_wandb(self) -> None:
        """Setup Weights & Biases logging."""
        try:
            import wandb
            
            run_name = self.training_config.run_name or f"trm-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
            
            wandb.init(
                project=self.training_config.wandb_project,
                name=run_name,
                config={
                    **self.model_config.to_dict(),
                    **self.training_config.to_dict(),
                    **self.data_config.to_dict(),
                },
            )
            
            # Watch model
            wandb.watch(self.model, log="all", log_freq=self.training_config.logging_steps)
            
            print(f"Initialized W&B logging: {run_name}")
            
        except ImportError:
            print("Warning: wandb not installed. Install with: pip install wandb")
            self.training_config.use_wandb = False
    
    def _create_optimizer_and_scheduler(
        self,
        num_training_steps: int,
    ) -> Tuple[torch.optim.Optimizer, Any]:
        """Create optimizer and learning rate scheduler."""
        # Create optimizer
        if self.training_config.optim == "adamw_torch":
            optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=self.training_config.learning_rate,
                weight_decay=self.training_config.weight_decay,
            )
        elif self.training_config.optim == "adafactor":
            try:
                from transformers import Adafactor
                optimizer = Adafactor(
                    self.model.parameters(),
                    lr=self.training_config.learning_rate,
                    scale_parameter=False,
                    relative_step=False,
                    warmup_init=False,
                )
            except ImportError:
                print("Warning: Adafactor not available, using AdamW")
                optimizer = torch.optim.AdamW(
                    self.model.parameters(),
                    lr=self.training_config.learning_rate,
                    weight_decay=self.training_config.weight_decay,
                )
        else:
            optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=self.training_config.learning_rate,
                weight_decay=self.training_config.weight_decay,
            )
        
        # Calculate warmup steps
        if self.training_config.warmup_steps is not None:
            warmup_steps = self.training_config.warmup_steps
        else:
            warmup_steps = int(num_training_steps * self.training_config.warmup_ratio)
        
        # Create scheduler
        scheduler_type = self.training_config.lr_scheduler_type
        
        if scheduler_type == "linear":
            scheduler = get_linear_schedule_with_warmup(
                optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=num_training_steps,
            )
        elif scheduler_type == "cosine":
            scheduler = get_cosine_schedule_with_warmup(
                optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=num_training_steps,
            )
        elif scheduler_type == "cosine_with_restarts":
            scheduler = get_cosine_schedule_with_warmup(
                optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=num_training_steps,
                num_cycles=3,
            )
        else:  # constant
            scheduler = get_constant_schedule_with_warmup(
                optimizer,
                num_warmup_steps=warmup_steps,
            )
        
        return optimizer, scheduler
    
    def train(
        self,
        dataset_path: Optional[str] = None,
        eval_dataset_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Main training method.
        
        Args:
            dataset_path: Path to training dataset (overrides config)
            eval_dataset_path: Path to evaluation dataset (optional)
            
        Returns:
            Dictionary containing training history and final metrics
        """
        # Update dataset path if provided
        if dataset_path:
            self.data_config.dataset_path = dataset_path
        if eval_dataset_path:
            self.data_config.validation_file = eval_dataset_path
        
        # Validate dataset path
        if not self.data_config.dataset_path:
            raise ValueError("Dataset path must be provided via config or argument")
        
        # Setup if not done yet
        if self.model is None:
            self.setup()
        
        # Load and prepare data
        print("\nPreparing data...")
        train_dataloader, val_dataloader = prepare_data(
            data_config=self.data_config,
            tokenizer=self.tokenizer,
            batch_size=self.training_config.batch_size,
            num_workers=self.training_config.dataloader_num_workers,
            seed=self.training_config.seed,
        )
        
        # Limit samples for debugging
        if self.training_config.max_train_samples:
            n_samples = min(len(train_dataloader.dataset), self.training_config.max_train_samples)
            from torch.utils.data import Subset
            indices = list(range(n_samples))
            train_dataloader.dataset = Subset(train_dataloader.dataset, indices)
            print(f"Limited to {n_samples} training samples")
        
        # Calculate total steps
        total_samples = len(train_dataloader.dataset)
        steps_per_epoch = len(train_dataloader)
        total_epochs = self.training_config.epochs
        total_steps = steps_per_epoch * total_epochs // self.training_config.gradient_accumulation_steps
        
        print(f"\nTraining Configuration:")
        print(f"  Total samples:     {total_samples}")
        print(f"  Epochs:            {total_epochs}")
        print(f"  Batch size:        {self.training_config.batch_size}")
        print(f"  Gradient accum.:   {self.training_config.gradient_accumulation_steps}")
        print(f"  Steps per epoch:   {steps_per_epoch}")
        print(f"  Total steps:       {total_steps}")
        print(f"  Learning rate:     {self.training_config.learning_rate}")
        print(f"  Device:            {self.device}")
        
        # Create output directory
        output_dir = Path(self.training_config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save config
        self.config.save_yaml(output_dir / "config.yaml")
        
        # Create optimizer and scheduler
        self.optimizer, self.scheduler = self._create_optimizer_and_scheduler(total_steps)
        
        # Resume from checkpoint if specified
        start_epoch = 0
        start_step = 0
        if self.training_config.resume_from_checkpoint:
            start_epoch, start_step = self._load_checkpoint(
                self.training_config.resume_from_checkpoint
            )
        
        # Training loop
        print(f"\nStarting training...")
        start_time = time.time()
        
        for epoch in range(start_epoch, total_epochs):
            self.current_epoch = epoch
            epoch_start_time = time.time()
            
            # Train one epoch
            epoch_metrics = self._train_epoch(
                train_dataloader,
                epoch,
                start_step if epoch == start_epoch else 0,
            )
            
            epoch_time = time.time() - epoch_start_time
            
            # Evaluate
            val_metrics = {}
            if val_dataloader and self.training_config.eval_strategy in ["epoch", "steps"]:
                val_metrics = self.evaluate(val_dataloader, epoch)
                
                # Check for improvement
                if val_metrics.get("loss", float("inf")) < self.best_loss:
                    self.best_loss = val_metrics["loss"]
                    self._save_best_model(output_dir)
            
            # Log metrics
            step_metrics = {
                "epoch": epoch,
                "train_loss": epoch_metrics["loss"],
                "train_perplexity": epoch_metrics.get("perplexity", 0),
                "learning_rate": self.scheduler.get_last_lr()[0],
                "epoch_time": epoch_time,
                **val_metrics,
            }
            self.training_history.append(step_metrics)
            
            # Print progress
            self._log_epoch(step_metrics, epoch, total_epochs)
            
            # Log to W&B
            if self.training_config.use_wandb:
                try:
                    import wandb
                    wandb.log(step_metrics)
                except Exception:
                    pass
            
            # Save checkpoint
            should_save = (
                self.training_config.save_strategy == "epoch" or
                (self.training_config.save_strategy == "steps" and 
                 (epoch + 1) % (self.training_config.save_steps // steps_per_epoch or 1) == 0)
            )
            
            if should_save:
                self._save_checkpoint(output_dir, epoch)
        
        # Final save
        self._save_checkpoint(output_dir, total_epochs - 1, is_final=True)
        
        total_time = time.time() - start_time
        print(f"\n{'=' * 60}")
        print(f"Training completed in {total_time/3600:.2f} hours ({total_time/60:.1f} minutes)")
        print(f"Final train loss: {self.training_history[-1]['train_loss']:.4f}")
        print(f"Best validation loss: {self.best_loss:.4f}")
        print(f"Model saved to: {output_dir.absolute()}")
        print(f"{'=' * 60}\n")
        
        # Close W&B
        if self.training_config.use_wandb:
            try:
                import wandb
                wandb.finish()
            except Exception:
                pass
        
        return {
            "history": self.training_history,
            "final_train_loss": self.training_history[-1]["train_loss"],
            "best_val_loss": self.best_loss,
            "total_time_seconds": total_time,
            "output_dir": str(output_dir.absolute()),
        }
    
    def _train_epoch(
        self,
        dataloader: DataLoader,
        epoch: int,
        start_step: int = 0,
    ) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        
        total_loss = 0.0
        total_samples = 0
        num_batches = 0
        
        accumulated_loss = 0.0
        
        for step, batch in enumerate(dataloader):
            # Skip batches if resuming
            if step < start_step:
                continue
            
            # Move batch to device
            batch = {k: v.to(self.device) for k, v in batch.items()}
            
            # Forward pass with mixed precision
            if self.scaler and (self.training_config.fp16 or self.training_config.bf16):
                with autocast(
                    dtype=torch.float16 if self.training_config.fp16 else torch.bfloat16
                ):
                    outputs = self.model(**batch)
                    loss = outputs.loss / self.training_config.gradient_accumulation_steps
                
                # Backward pass
                self.scaler.scale(loss).backward()
            else:
                outputs = self.model(**batch)
                loss = outputs.loss / self.training_config.gradient_accumulation_steps
                loss.backward()
            
            accumulated_loss += loss.item() * self.training_config.gradient_accumulation_steps
            total_loss += loss.item() * self.training_config.gradient_accumulation_steps
            num_batches += 1
            total_samples += batch["input_ids"].size(0)
            
            # Gradient accumulation
            if (step + 1) % self.training_config.gradient_accumulation_steps == 0:
                # Clip gradients
                if self.scaler:
                    self.scaler.unscale_(self.optimizer)
                
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.training_config.max_grad_norm,
                )
                
                # Optimizer step
                if self.scaler:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                
                self.scheduler.step()
                self.optimizer.zero_grad()
                
                self.global_step += 1
                
                # Logging
                if self.global_step % self.training_config.logging_steps == 0:
                    avg_loss = accumulated_loss / self.training_config.logging_steps
                    perplexity = math.exp(avg_loss) if avg_loss < 20 else float("inf")
                    
                    self._log_step(avg_loss, perplexity, epoch, step, len(dataloader))
                    
                    if self.training_config.use_wandb:
                        try:
                            import wandb
                            wandb.log({
                                "train_loss": avg_loss,
                                "perplexity": perplexity,
                                "learning_rate": self.scheduler.get_last_lr()[0],
                                "global_step": self.global_step,
                            })
                        except Exception:
                            pass
                    
                    accumulated_loss = 0.0
        
        avg_loss = total_loss / max(num_batches, 1)
        perplexity = math.exp(avg_loss) if avg_loss < 20 else float("inf")
        
        return {
            "loss": avg_loss,
            "perplexity": perplexity,
            "samples_processed": total_samples,
        }
    
    @torch.no_grad()
    def evaluate(
        self,
        dataloader: DataLoader,
        epoch: int = 0,
    ) -> Dict[str, float]:
        """Evaluate model on validation set."""
        self.model.eval()
        
        total_loss = 0.0
        num_batches = 0
        
        for batch in dataloader:
            batch = {k: v.to(self.device) for k, v in batch.items()}
            
            if self.scaler and (self.training_config.fp16 or self.training_config.bf16):
                with autocast(
                    dtype=torch.float16 if self.training_config.fp16 else torch.bfloat16
                ):
                    outputs = self.model(**batch)
            else:
                outputs = self.model(**batch)
            
            total_loss += outputs.loss.item()
            num_batches += 1
        
        avg_loss = total_loss / max(num_batches, 1)
        perplexity = math.exp(avg_loss) if avg_loss < 20 else float("inf")
        
        return {
            "val_loss": avg_loss,
            "val_perplexity": perplexity,
        }
    
    def _log_step(
        self,
        loss: float,
        perplexity: float,
        epoch: int,
        step: int,
        total_steps: int,
    ) -> None:
        """Log training step information."""
        progress = (step + 1) / total_steps * 100
        print(
            f"[Epoch {epoch+1}] [{step+1}/{total_steps}] "
            f"({progress:.0f}%) | "
            f"Loss: {loss:.4f} | "
            f"PPL: {perplexity:.2f} | "
            f"LR: {self.scheduler.get_last_lr()[0]:.2e}"
        )
    
    def _log_epoch(self, metrics: Dict[str, float], epoch: int, total_epochs: int) -> None:
        """Log epoch summary."""
        print(
            f"\nEpoch {epoch+1}/{total_epochs} Summary:"
            f"\n  Train Loss:      {metrics['train_loss']:.4f}"
            f"\n  Train PPL:       {metrics.get('train_perplexity', 0):.2f}"
        )
        
        if "val_loss" in metrics:
            print(
                f"  Val Loss:        {metrics['val_loss']:.4f}"
                f"\n  Val PPL:         {metrics.get('val_perplexity', 0):.2f}"
            )
        
        print(f"  Epoch Time:      {metrics['epoch_time']:.1f}s\n")
    
    def _save_checkpoint(
        self,
        output_dir: Path,
        epoch: int,
        is_final: bool = False,
    ) -> None:
        """Save training checkpoint."""
        if is_final:
            checkpoint_dir = output_dir / "final"
        else:
            checkpoint_dir = output_dir / f"checkpoint-epoch-{epoch+1}"
        
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model and tokenizer
        save_model_checkpoint(
            self.model,
            self.tokenizer,
            checkpoint_dir,
        )
        
        # Save training state
        state = {
            "epoch": epoch + 1,
            "global_step": self.global_step,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_loss": self.best_loss,
            "training_history": self.training_history,
        }
        
        if self.scaler:
            state["scaler_state_dict"] = self.scaler.state_dict()
        
        torch.save(state, checkpoint_dir / "trainer_state.pt")
        
        # Clean up old checkpoints
        if self.training_config.save_total_limit > 0:
            checkpoints = sorted(output_dir.glob("checkpoint-*"))
            while len(checkpoints) > self.training_config.save_total_limit:
                oldest = checkpoints.pop(0)
                import shutil
                shutil.rmtree(oldest)
                print(f"Removed old checkpoint: {oldest.name}")
    
    def _save_best_model(self, output_dir: Path) -> None:
        """Save best model based on validation loss."""
        best_dir = output_dir / "best"
        best_dir.mkdir(parents=True, exist_ok=True)
        
        save_model_checkpoint(
            self.model,
            self.tokenizer,
            best_dir,
        )
        
        print(f"Saved new best model (loss: {self.best_loss:.4f})")
    
    def _load_checkpoint(self, checkpoint_path: str) -> Tuple[int, int]:
        """Load training state from checkpoint."""
        checkpoint_path = Path(checkpoint_path)
        state_path = checkpoint_path / "trainer_state.pt"
        
        if not state_path.exists():
            raise FileNotFoundError(f"No trainer state found at {checkpoint_path}")
        
        state = torch.load(state_path, map_location=self.device)
        
        # Load model weights
        self.model = AutoModelForCausalLM.from_pretrained(checkpoint_path)
        self.model.to(self.device)
        
        # Load optimizer and scheduler states
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        self.scheduler.load_state_dict(state["scheduler_state_dict"])
        
        # Restore training state
        self.global_step = state["global_step"]
        self.best_loss = state["best_loss"]
        self.training_history = state.get("training_history", [])
        
        # Load scaler state if exists
        if self.scaler and "scaler_state_dict" in state:
            self.scaler.load_state_dict(state["scaler_state_dict"])
        
        print(f"Resumed from checkpoint: {checkpoint_path}")
        print(f"  Starting from epoch {state['epoch']}, step {state['global_step']}")
        
        return state["epoch"], state["global_step"]
    
    def generate(
        self,
        prompt: str,
        max_length: int = 100,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.95,
        do_sample: bool = True,
        num_return_sequences: int = 1,
    ) -> List[str]:
        """
        Generate text from a prompt.
        
        Args:
            prompt: Input text prompt
            max_length: Maximum length of generated text
            temperature: Sampling temperature (higher = more random)
            top_k: Top-k sampling parameter
            top_p: Nucleus sampling parameter
            do_sample: Whether to sample (False = greedy)
            num_return_sequences: Number of sequences to generate
            
        Returns:
            List of generated text strings
        """
        if self.model is None:
            raise RuntimeError("Model not initialized. Call setup() or train() first.")
        
        self.model.eval()
        
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.data_config.max_seq_length - max_length,
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                do_sample=do_sample,
                num_return_sequences=num_return_sequences,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        
        generated_texts = []
        for output in outputs:
            text = self.tokenizer.decode(output, skip_special_tokens=True)
            generated_texts.append(text)
        
        return generated_texts


class EasyTrainer(Trainer):
    """
    Simplified trainer interface for quick experiments.
    
    Provides an even simpler API with sensible defaults.
    
    Example:
        >>> trainer = EasyTrainer(
        ...     model_size="mini",  # 'tiny', 'mini', 'gpt2-small', etc.
        ...     dataset="my_data.jsonl",
        ...     epochs=3,
        ... )
        >>> results = trainer.train()
    """
    
    def __init__(
        self,
        model_size: str = "mini",
        dataset: str = "",
        epochs: int = 3,
        batch_size: int = 8,
        learning_rate: float = 5e-5,
        output_dir: str = "./output",
        max_length: int = 256,
        fp16: bool = False,
    ):
        """
        Initialize easy trainer.
        
        Args:
            model_size: Preset model size ('tiny', 'mini', 'gpt2-small', etc.)
            dataset: Path to training dataset
            epochs: Number of training epochs
            batch_size: Training batch size
            learning_rate: Learning rate
            output_dir: Output directory
            max_length: Maximum sequence length
            fp16: Use FP16 mixed precision
        """
        # Get preset model config
        model_config = ModelConfig.from_preset(model_size)
        
        # Create training config
        training_config = TrainingConfig(
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            output_dir=output_dir,
            fp16=fp16,
        )
        
        # Create data config
        data_config = DataConfig(
            dataset_path=dataset,
            max_seq_length=max_length,
        )
        
        super().__init__(
            model_config=model_config,
            training_config=training_config,
            data_config=data_config,
        )
