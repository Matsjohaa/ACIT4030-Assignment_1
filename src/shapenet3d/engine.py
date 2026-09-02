"""Shared training / evaluation engine used by all three classifiers.

Keeping a single engine guarantees the three models are trained and scored with
an identical protocol, so their reported accuracies are directly comparable.
It transparently handles both tensor inputs (voxel grids, point clouds) and
PyTorch3D ``Meshes`` inputs (mesh GCN).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def _to_device(inputs, device):
    """Move either a tensor or a PyTorch3D Meshes object to ``device``."""
    if torch.is_tensor(inputs):
        return inputs.to(device, non_blocking=True)
    # PyTorch3D structures (Meshes, Pointclouds) expose ``.to``.
    return inputs.to(device)


@dataclass
class EpochStats:
    loss: float
    accuracy: float


@dataclass
class TrainResult:
    model_name: str
    modality: str
    history: Dict[str, List[float]] = field(default_factory=dict)
    best_val_accuracy: float = 0.0
    test_accuracy: float = 0.0
    per_class_accuracy: Dict[str, float] = field(default_factory=dict)
    confusion_matrix: List[List[int]] = field(default_factory=list)
    num_parameters: int = 0
    train_seconds: float = 0.0

    def to_json(self) -> Dict:
        return {
            "model_name": self.model_name,
            "modality": self.modality,
            "history": self.history,
            "best_val_accuracy": self.best_val_accuracy,
            "test_accuracy": self.test_accuracy,
            "per_class_accuracy": self.per_class_accuracy,
            "confusion_matrix": self.confusion_matrix,
            "num_parameters": self.num_parameters,
            "train_seconds": self.train_seconds,
        }


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    aux_loss_fn: Optional[Callable[[nn.Module], torch.Tensor]] = None,
) -> EpochStats:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    correct = 0
    total = 0

    torch.set_grad_enabled(is_train)
    for inputs, labels in loader:
        inputs = _to_device(inputs, device)
        labels = labels.to(device, non_blocking=True)

        logits = model(inputs)
        loss = criterion(logits, labels)
        if aux_loss_fn is not None:
            loss = loss + aux_loss_fn(model)

        if is_train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    torch.set_grad_enabled(True)
    return EpochStats(loss=total_loss / max(total, 1), accuracy=correct / max(total, 1))


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
):
    """Return (accuracy, confusion_matrix) over a loader."""
    model.eval()
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    for inputs, labels in loader:
        inputs = _to_device(inputs, device)
        labels = labels.to(device)
        preds = model(inputs).argmax(dim=1)
        for t, p in zip(labels.cpu().numpy(), preds.cpu().numpy()):
            confusion[t, p] += 1
    accuracy = float(np.trace(confusion) / max(confusion.sum(), 1))
    return accuracy, confusion


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    class_names: List[str],
    model_name: str,
    modality: str,
    epochs: int = 30,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    aux_loss_fn: Optional[Callable[[nn.Module], torch.Tensor]] = None,
    output_dir: str | Path = "results",
    verbose: bool = True,
) -> TrainResult:
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / "best.pt"

    result = TrainResult(model_name=model_name, modality=modality)
    result.num_parameters = count_parameters(model)
    result.history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    best_val = 0.0
    start = time.time()
    for epoch in range(1, epochs + 1):
        train_stats = run_epoch(
            model, train_loader, criterion, device, optimizer, aux_loss_fn
        )
        val_stats = run_epoch(model, val_loader, criterion, device, None, None)
        scheduler.step()

        result.history["train_loss"].append(train_stats.loss)
        result.history["train_acc"].append(train_stats.accuracy)
        result.history["val_loss"].append(val_stats.loss)
        result.history["val_acc"].append(val_stats.accuracy)

        if val_stats.accuracy > best_val:
            best_val = val_stats.accuracy
            torch.save(model.state_dict(), ckpt_path)

        if verbose:
            print(
                f"[{model_name}] epoch {epoch:3d}/{epochs} "
                f"train_loss={train_stats.loss:.4f} train_acc={train_stats.accuracy:.4f} "
                f"val_loss={val_stats.loss:.4f} val_acc={val_stats.accuracy:.4f}",
                flush=True,
            )

    result.best_val_accuracy = best_val
    result.train_seconds = time.time() - start

    # Restore best checkpoint before the final test evaluation.
    if ckpt_path.is_file():
        model.load_state_dict(torch.load(ckpt_path, map_location=device))

    test_acc, confusion = evaluate(model, test_loader, device, len(class_names))
    result.test_accuracy = test_acc
    result.confusion_matrix = confusion.tolist()
    per_class = {}
    for i, name in enumerate(class_names):
        denom = confusion[i].sum()
        per_class[name] = float(confusion[i, i] / denom) if denom > 0 else 0.0
    result.per_class_accuracy = per_class

    with (output_dir / "result.json").open("w") as f:
        json.dump(result.to_json(), f, indent=2)

    if verbose:
        print(
            f"[{model_name}] DONE best_val_acc={best_val:.4f} "
            f"test_acc={test_acc:.4f} params={result.num_parameters:,} "
            f"time={result.train_seconds:.1f}s",
            flush=True,
        )
    return result
