"""Losses and metric tracking utilities for training scripts.

Provides CombinedLoss (BCE + Dice), FocalLoss, and a MetricsTracker that
accumulates values for both segmentation and classification tasks.
"""
from typing import Dict, Any
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix


class CombinedLoss(nn.Module):
    """Weighted combination of BCEWithLogits and Dice loss."""
    def __init__(self, bce_weight: float = 0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        intersection = (probs * targets).sum(dim=(1, 2, 3))
        union = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
        dice = (2.0 * intersection + 1e-6) / (union + 1e-6)
        dice_loss = 1.0 - dice.mean()
        return self.bce_weight * bce_loss + (1 - self.bce_weight) * dice_loss


class FocalLoss(nn.Module):
    """Focal Loss for classification (multi-class supported via cross entropy on logits)."""
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # targets: LongTensor of shape [batch]
        ce = nn.functional.cross_entropy(logits, targets, reduction='none')
        p_t = torch.exp(-ce)
        loss = self.alpha * (1 - p_t) ** self.gamma * ce
        return loss.mean()


class MetricsTracker:
    """Accumulate simple metrics for segmentation and classification."""
    def __init__(self):
        # segmentation accumulators
        self.seg_losses = []
        self.seg_preds = []
        self.seg_targets = []

        # classification accumulators
        self.cls_losses = []
        self.cls_preds = []
        self.cls_targets = []

    def update_segmentation(self, loss: float, outputs: torch.Tensor, targets: torch.Tensor):
        self.seg_losses.append(float(loss))
        probs = torch.sigmoid(outputs).detach().cpu().numpy()
        preds = (probs > 0.5).astype(np.uint8)
        self.seg_preds.append(preds)
        self.seg_targets.append(targets.detach().cpu().numpy().astype(np.uint8))

    def get_segmentation_metrics(self) -> Dict[str, Any]:
        if len(self.seg_losses) == 0:
            return {'loss': 0.0, 'dice': 0.0, 'iou': 0.0}
        loss = float(np.mean(self.seg_losses))
        preds = np.concatenate(self.seg_preds, axis=0)
        targets = np.concatenate(self.seg_targets, axis=0)
        # compute dice and iou per sample
        eps = 1e-6
        dice_scores = []
        iou_scores = []
        for p, t in zip(preds, targets):
            p = p.reshape(-1)
            t = t.reshape(-1)
            inter = (p & t).sum()
            union = (p | t).sum()
            dice = (2.0 * inter + eps) / (p.sum() + t.sum() + eps)
            iou = (inter + eps) / (union + eps)
            dice_scores.append(dice)
            iou_scores.append(iou)
        return {'loss': loss, 'dice': float(np.mean(dice_scores)), 'iou': float(np.mean(iou_scores))}

    def update_classification(self, loss: float, outputs: torch.Tensor, targets: torch.Tensor):
        self.cls_losses.append(float(loss))
        probs = nn.functional.softmax(outputs, dim=1).detach().cpu().numpy()
        preds = probs.argmax(axis=1)
        self.cls_preds.append(preds)
        self.cls_targets.append(targets.detach().cpu().numpy())

    def get_classification_metrics(self) -> Dict[str, Any]:
        if len(self.cls_losses) == 0:
            return {'loss': 0.0, 'accuracy': 0.0, 'f1': 0.0}
        loss = float(np.mean(self.cls_losses))
        preds = np.concatenate(self.cls_preds, axis=0)
        targets = np.concatenate(self.cls_targets, axis=0)
        acc = accuracy_score(targets, preds)
        f1 = f1_score(targets, preds, average='macro')
        out = {'loss': loss, 'accuracy': float(acc), 'f1': float(f1)}
        # Add AUC for binary case
        try:
            if len(np.unique(targets)) == 2:
                # need probabilities to compute AUC; skip if not available
                pass
        except Exception:
            pass
        # Confusion matrix optional
        try:
            out['confusion_matrix'] = confusion_matrix(targets, preds)
        except Exception:
            pass
        return out
"""Loss functions and metrics for segmentation and classification."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import numpy as np
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report


class DiceLoss(nn.Module):
    """Dice loss for segmentation tasks."""
    
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: Predictions [B, C, H, W] (logits or probabilities)
            target: Ground truth [B, C, H, W]
        """
        pred = torch.sigmoid(pred)  # Convert logits to probabilities
        
        # Flatten
        pred = pred.view(-1)
        target = target.view(-1)
        
        intersection = (pred * target).sum()
        dice = (2. * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)
        
        return 1 - dice


class CombinedLoss(nn.Module):
    """Combined BCE + Dice loss for segmentation."""
    
    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(pred, target)
        dice_loss = self.dice(pred, target)
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


class FocalLoss(nn.Module):
    """Focal loss for handling class imbalance."""
    
    def __init__(self, alpha=None, gamma: float = 2.0):
        """
        Args:
            alpha: Class weights (can be scalar float or tensor of shape [num_classes])
            gamma: Focusing parameter
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: Predictions [B, num_classes]
            target: Ground truth class indices [B]
        """
        ce_loss = F.cross_entropy(pred, target, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        
        # Apply class weights if provided
        if self.alpha is not None:
            if isinstance(self.alpha, (float, int)):
                focal_loss = self.alpha * focal_loss
            else:
                # alpha is a tensor of class weights [num_classes]
                alpha_t = self.alpha[target]
                focal_loss = alpha_t * focal_loss
        
        return focal_loss.mean()


def dice_coefficient(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
    """
    Calculate Dice coefficient for segmentation.
    
    Args:
        pred: Predictions [B, 1, H, W] (logits)
        target: Ground truth [B, 1, H, W]
        threshold: Threshold for binarization
    
    Returns:
        Dice coefficient (0-1)
    """
    with torch.no_grad():
        pred = torch.sigmoid(pred) > threshold
        pred = pred.float()
        
        intersection = (pred * target).sum()
        union = pred.sum() + target.sum()
        
        if union == 0:
            return 1.0 if intersection == 0 else 0.0
        
        dice = (2. * intersection) / union
        return dice.item()


def iou_score(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
    """
    Calculate Intersection over Union (IoU) for segmentation.
    
    Args:
        pred: Predictions [B, 1, H, W] (logits)
        target: Ground truth [B, 1, H, W]
        threshold: Threshold for binarization
    
    Returns:
        IoU score (0-1)
    """
    with torch.no_grad():
        pred = torch.sigmoid(pred) > threshold
        pred = pred.float()
        
        intersection = (pred * target).sum()
        union = pred.sum() + target.sum() - intersection
        
        if union == 0:
            return 1.0 if intersection == 0 else 0.0
        
        iou = intersection / union
        return iou.item()


def pixel_accuracy(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
    """Calculate pixel-wise accuracy."""
    with torch.no_grad():
        pred = torch.sigmoid(pred) > threshold
        pred = pred.float()
        
        correct = (pred == target).sum()
        total = target.numel()
        
        return (correct / total).item()


class MetricsTracker:
    """Track and compute metrics during training."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset all metrics."""
        self.losses = []
        self.dice_scores = []
        self.iou_scores = []
        self.accuracies = []
        self.predictions = []
        self.targets = []
    
    def update_segmentation(
        self,
        loss: float,
        pred: torch.Tensor,
        target: torch.Tensor,
        threshold: float = 0.5,
    ):
        """Update metrics for segmentation batch."""
        self.losses.append(loss)
        self.dice_scores.append(dice_coefficient(pred, target, threshold))
        self.iou_scores.append(iou_score(pred, target, threshold))
        self.accuracies.append(pixel_accuracy(pred, target, threshold))
    
    def update_classification(
        self,
        loss: float,
        pred: torch.Tensor,
        target: torch.Tensor,
    ):
        """Update metrics for classification batch."""
        self.losses.append(loss)
        
        # Store predictions and targets for metrics computation
        pred_probs = F.softmax(pred, dim=1)
        pred_classes = pred_probs.argmax(dim=1)
        
        self.predictions.extend(pred_classes.cpu().numpy())
        self.targets.extend(target.cpu().numpy())
    
    def get_segmentation_metrics(self) -> dict:
        """Compute average segmentation metrics."""
        return {
            'loss': np.mean(self.losses),
            'dice': np.mean(self.dice_scores),
            'iou': np.mean(self.iou_scores),
            'pixel_acc': np.mean(self.accuracies),
        }
    
    def get_classification_metrics(self, num_classes: int = 3) -> dict:
        """Compute classification metrics."""
        from sklearn.metrics import accuracy_score, precision_recall_fscore_support
        
        acc = accuracy_score(self.targets, self.predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            self.targets, self.predictions, average='weighted', zero_division=0
        )
        
        metrics = {
            'loss': np.mean(self.losses),
            'accuracy': acc,
            'precision': precision,
            'recall': recall,
            'f1': f1,
        }
        
        # Add confusion matrix
        if len(np.unique(self.targets)) > 1:
            cm = confusion_matrix(self.targets, self.predictions)
            metrics['confusion_matrix'] = cm
        
        return metrics
    
    def print_metrics(self, prefix: str = "", task: str = "segmentation"):
        """Print formatted metrics."""
        if task == "segmentation":
            metrics = self.get_segmentation_metrics()
            print(f"{prefix}Loss: {metrics['loss']:.4f} | "
                  f"Dice: {metrics['dice']:.4f} | "
                  f"IoU: {metrics['iou']:.4f} | "
                  f"Acc: {metrics['pixel_acc']:.4f}")
        else:
            metrics = self.get_classification_metrics()
            print(f"{prefix}Loss: {metrics['loss']:.4f} | "
                  f"Acc: {metrics['accuracy']:.4f} | "
                  f"F1: {metrics['f1']:.4f}")
            
            if 'confusion_matrix' in metrics:
                print(f"{prefix}Confusion Matrix:\n{metrics['confusion_matrix']}")
