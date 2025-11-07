"""Utility helpers for training: checkpointing, early stopping, logging, schedulers."""
from pathlib import Path
import json
import time
from typing import Dict, Any, Optional
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter


class ModelCheckpoint:
    def __init__(self, checkpoint_dir: Path, model_name: str = 'model', monitor: str = 'val_loss',
                 mode: str = 'min', save_best_only: bool = True):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = model_name
        self.monitor = monitor
        self.mode = mode
        self.save_best_only = save_best_only
        self.best = None

    def _is_better(self, current, best):
        if best is None:
            return True
        if self.mode == 'min':
            return current < best
        return current > best

    def save(self, model: torch.nn.Module, optimizer: Optional[torch.optim.Optimizer], epoch: int,
             metrics: Dict[str, Any], scheduler_state_dict: Optional[Dict[str, Any]] = None,
             **kwargs):
        current = metrics.get(self.monitor)
        if current is None:
            # If monitor metric not provided, always save
            current = 0.0

        save_best = True
        if self.save_best_only:
            if self._is_better(current, self.best):
                self.best = current
                save_best = True
            else:
                save_best = False

        timestamp = time.strftime('%Y%m%d-%H%M%S')
        fname = f"{self.model_name}_epoch{epoch}_{timestamp}.pth"
        path = self.checkpoint_dir / fname
        state = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict() if optimizer is not None else None,
            'metrics': metrics,
            'scheduler': scheduler_state_dict,
        }
        torch.save(state, path)

        if save_best:
            best_path = self.checkpoint_dir / f"{self.model_name}_best.pth"
            torch.save(state, best_path)

        # Also write a 'last' pointer
        last_path = self.checkpoint_dir / f"{self.model_name}_last.pth"
        torch.save(state, last_path)

        return path


class EarlyStopping:
    def __init__(self, patience: int = 10, mode: str = 'min', verbose: bool = True):
        self.patience = patience
        self.mode = mode
        self.verbose = verbose
        self.best = None
        self.num_bad_epochs = 0

    def __call__(self, metric_value: float, epoch: int) -> bool:
        if self.best is None:
            self.best = metric_value
            return False

        is_better = (metric_value < self.best) if self.mode == 'min' else (metric_value > self.best)
        if is_better:
            self.best = metric_value
            self.num_bad_epochs = 0
            return False
        else:
            self.num_bad_epochs += 1
            if self.verbose:
                print(f"EarlyStopping: no improvement for {self.num_bad_epochs}/{self.patience} epochs")
            return self.num_bad_epochs >= self.patience


class TrainingLogger:
    def __init__(self, log_dir: Path, experiment_name: str = 'run'):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(self.log_dir / experiment_name))
        self.experiment_name = experiment_name
        self.log_file = self.log_dir / f"{experiment_name}_training_log.jsonl"

    def set_config(self, config: Dict[str, Any]):
        cfg_path = self.log_dir / f"{self.experiment_name}_config.json"
        with open(cfg_path, 'w') as f:
            json.dump(config, f, indent=2)
        self.config = config

    def log_epoch(self, epoch: int, train_metrics: Dict[str, Any], val_metrics: Dict[str, Any]):
        # TensorBoard scalars
        for k, v in train_metrics.items():
            if isinstance(v, (int, float)):
                self.writer.add_scalar(f"train/{k}", v, epoch)
        for k, v in val_metrics.items():
            if isinstance(v, (int, float)):
                self.writer.add_scalar(f"val/{k}", v, epoch)

        # Append JSON line to log file
        record = {
            'epoch': epoch,
            'train': train_metrics,
            'val': val_metrics,
        }
        with open(self.log_file, 'a') as f:
            f.write(json.dumps(record) + "\n")

    def print_summary(self):
        print(f"Training logs written to {self.log_file}")
    
    def close(self):
        """Close the TensorBoard writer."""
        if hasattr(self, 'writer'):
            self.writer.close()


def get_lr_scheduler(optimizer: torch.optim.Optimizer, scheduler_type: str = 'cosine', **kwargs):
    if scheduler_type == 'cosine':
        T_max = kwargs.get('T_max', 50)
        eta_min = kwargs.get('eta_min', 1e-6)
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=T_max, eta_min=eta_min)
    elif scheduler_type == 'step':
        step_size = kwargs.get('step_size', 10)
        gamma = kwargs.get('gamma', 0.1)
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
    else:
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min')
"""Training utilities: checkpointing, early stopping, learning rate scheduling."""
import torch
import torch.nn as nn
from pathlib import Path
from typing import Optional, Dict, Any
import json
from datetime import datetime


class ModelCheckpoint:
    """Save model checkpoints during training."""
    
    def __init__(
        self,
        checkpoint_dir: str,
        model_name: str = "model",
        monitor: str = "val_loss",
        mode: str = "min",
        save_best_only: bool = True,
        verbose: bool = True,
    ):
        """
        Args:
            checkpoint_dir: Directory to save checkpoints
            model_name: Name prefix for checkpoint files
            monitor: Metric to monitor
            mode: 'min' or 'max'
            save_best_only: Only save when monitored metric improves
            verbose: Print save messages
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = model_name
        self.monitor = monitor
        self.mode = mode
        self.save_best_only = save_best_only
        self.verbose = verbose
        
        self.best_score = float('inf') if mode == 'min' else float('-inf')
        self.best_epoch = 0
    
    def _is_improvement(self, score: float) -> bool:
        """Check if score is an improvement."""
        if self.mode == 'min':
            return score < self.best_score
        else:
            return score > self.best_score
    
    def save(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        metrics: Dict[str, float],
        **kwargs
    ):
        """Save checkpoint if metric improved."""
        score = metrics.get(self.monitor)
        if score is None:
            print(f"Warning: Metric '{self.monitor}' not found in metrics")
            return
        
        if not self.save_best_only or self._is_improvement(score):
            # Update best score
            if self._is_improvement(score):
                self.best_score = score
                self.best_epoch = epoch
            
            # Prepare checkpoint
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'metrics': metrics,
                'best_score': self.best_score,
                'best_epoch': self.best_epoch,
                **kwargs
            }
            
            # Save checkpoint
            if self.save_best_only:
                filename = f"{self.model_name}_best.pth"
            else:
                filename = f"{self.model_name}_epoch_{epoch:03d}.pth"
            
            filepath = self.checkpoint_dir / filename
            torch.save(checkpoint, filepath)
            
            if self.verbose:
                print(f"Saved checkpoint: {filepath} (epoch {epoch}, {self.monitor}={score:.4f})")
    
    def load_best(self, model: nn.Module, optimizer: Optional[torch.optim.Optimizer] = None) -> Dict[str, Any]:
        """Load best checkpoint."""
        filepath = self.checkpoint_dir / f"{self.model_name}_best.pth"
        if not filepath.exists():
            raise FileNotFoundError(f"No checkpoint found at {filepath}")
        
        checkpoint = torch.load(filepath)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        if optimizer is not None:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.verbose:
            print(f"Loaded checkpoint from {filepath} (epoch {checkpoint['epoch']})")
        
        return checkpoint


class EarlyStopping:
    """Early stopping to stop training when monitored metric stops improving."""
    
    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.0,
        mode: str = "min",
        verbose: bool = True,
    ):
        """
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
            mode: 'min' or 'max'
            verbose: Print messages
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose
        
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0
    
    def __call__(self, score: float, epoch: int) -> bool:
        """
        Check if training should stop.
        
        Returns:
            True if training should stop, False otherwise
        """
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
            return False
        
        # Check for improvement
        if self.mode == 'min':
            improved = score < (self.best_score - self.min_delta)
        else:
            improved = score > (self.best_score + self.min_delta)
        
        if improved:
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
        else:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping counter: {self.counter}/{self.patience}")
            
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print(f"Early stopping triggered! Best epoch was {self.best_epoch}")
                return True
        
        return False


class TrainingLogger:
    """Log training metrics to file."""
    
    def __init__(self, log_dir: str, experiment_name: str = "experiment"):
        """
        Args:
            log_dir: Directory to save logs
            experiment_name: Name of experiment
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = self.log_dir / f"{experiment_name}_{timestamp}.json"
        
        self.history = {
            'train': [],
            'val': [],
            'config': {},
        }
    
    def set_config(self, config: Dict[str, Any]):
        """Set experiment configuration."""
        self.history['config'] = config
    
    def log_epoch(self, epoch: int, train_metrics: Dict[str, float], val_metrics: Dict[str, float]):
        """Log metrics for an epoch."""
        self.history['train'].append({'epoch': epoch, **train_metrics})
        self.history['val'].append({'epoch': epoch, **val_metrics})
        
        # Save to file
        self._save()
    
    def _save(self):
        """Save history to JSON file."""
        # Convert numpy arrays to lists for JSON serialization
        import numpy as np
        
        def convert(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            return obj
        
        history_json = json.dumps(self.history, default=convert, indent=2)
        
        with open(self.log_file, 'w') as f:
            f.write(history_json)
    
    def print_summary(self):
        """Print training summary."""
        if not self.history['train']:
            print("No training history available")
            return
        
        print("\n" + "="*50)
        print("Training Summary")
        print("="*50)
        
        # Best epoch
        val_losses = [e.get('loss', float('inf')) for e in self.history['val']]
        best_epoch = val_losses.index(min(val_losses))
        
        print(f"Best epoch: {best_epoch + 1}")
        print(f"Best val loss: {val_losses[best_epoch]:.4f}")
        
        # Final epoch
        final_train = self.history['train'][-1]
        final_val = self.history['val'][-1]
        
        print(f"\nFinal epoch ({final_train['epoch']}):")
        
        # Filter out non-scalar values (like confusion_matrix)
        train_scalars = {k: v for k, v in final_train.items() 
                        if k != 'epoch' and not isinstance(v, (list, np.ndarray))}
        val_scalars = {k: v for k, v in final_val.items() 
                      if k != 'epoch' and not isinstance(v, (list, np.ndarray))}
        
        print(f"  Train - {', '.join(f'{k}: {v:.4f}' for k, v in train_scalars.items())}")
        print(f"  Val   - {', '.join(f'{k}: {v:.4f}' for k, v in val_scalars.items())}")
        print("="*50 + "\n")


def get_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_type: str = "cosine",
    **kwargs
) -> torch.optim.lr_scheduler._LRScheduler:
    """
    Get learning rate scheduler.
    
    Args:
        optimizer: PyTorch optimizer
        scheduler_type: Type of scheduler ('cosine', 'step', 'plateau')
        **kwargs: Additional arguments for scheduler
    
    Returns:
        Learning rate scheduler
    """
    if scheduler_type == "cosine":
        T_max = kwargs.get('T_max', 50)
        eta_min = kwargs.get('eta_min', 1e-6)
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=T_max, eta_min=eta_min)
    
    elif scheduler_type == "step":
        step_size = kwargs.get('step_size', 10)
        gamma = kwargs.get('gamma', 0.1)
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
    
    elif scheduler_type == "plateau":
        mode = kwargs.get('mode', 'min')
        factor = kwargs.get('factor', 0.1)
        patience = kwargs.get('patience', 5)
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode=mode, factor=factor, patience=patience, verbose=True
        )
    
    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")
