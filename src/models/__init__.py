"""FASE 2 — Segmentação e classificação de corrosão com PyTorch."""

from .dataset import (
    NUM_CLASSES,
    CLASS_LABELS,
    CorrosionSegmentationDataset,
    get_train_transform,
    get_val_transform,
)
from .unet import UNet
from .metrics import confusion_matrix, metrics_from_confusion_matrix
from .train import CombinedLoss

__all__ = [
    "NUM_CLASSES",
    "CLASS_LABELS",
    "CorrosionSegmentationDataset",
    "get_train_transform",
    "get_val_transform",
    "UNet",
    "confusion_matrix",
    "metrics_from_confusion_matrix",
    "CombinedLoss",
]
