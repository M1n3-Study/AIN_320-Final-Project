"""Level 2: fine-tune the top backbone blocks on library images.

Architecture.md 1.3, 3.5, 3.7:

- start from the **pretrained** backbone (always, so results do not drift
  across retrainings),
- unfreeze only the last ``training.unfreeze_blocks`` blocks; the rest stays
  frozen and in eval mode,
- a temporary linear head is trained together with them (``lr_head``), the
  unfrozen blocks use the smaller ``lr_backbone``,
- augmentation (crop, flip, colour) on training images only; validation uses
  the normal deterministic preprocessing,
- class-balanced, correction-weighted loss,
- mixed precision on CUDA, early stopping on validation accuracy; the best
  epoch's weights are kept.

The result is a set of backbone weights. The temporary head is discarded:
afterwards the library is re-embedded with the new backbone and a Level 1
style head is fitted on those embeddings, so sorting keeps the same
similarity + classifier design.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from imgsort.config import Config
from imgsort.model.backbone import Backbone, load_backbone, top_blocks
from imgsort.model.preprocess import build_train_transform, build_transform, load_image, to_rgb

EpochCallback = Callable[[dict], None]


class ImageListDataset(Dataset):
    """Images from a list of paths with integer labels and sample weights."""

    def __init__(self, paths: list[Path], labels: list[int], weights: np.ndarray, transform) -> None:
        self.paths, self.labels, self.weights, self.transform = paths, labels, weights, transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        img = to_rgb(load_image(self.paths[i]))
        return self.transform(img), self.labels[i], float(self.weights[i])


@dataclass
class FinetuneResult:
    backbone_state: dict  # best epoch, on CPU
    history: list[dict] = field(default_factory=list)  # epoch, train_loss, val_accuracy, seconds
    best_epoch: int = 0
    best_val_accuracy: float = 0.0
    device: str = "cpu"
    seconds: float = 0.0
    stopped_early: bool = False


class _Classifier(nn.Module):
    def __init__(self, backbone: Backbone, n_classes: int) -> None:
        super().__init__()
        self.backbone = backbone.model
        self.head = nn.Linear(backbone.embedding_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


def _set_trainable(backbone: Backbone, n_blocks: int) -> list[nn.Parameter]:
    """Freeze everything, then unfreeze the top blocks; returns their parameters."""
    backbone.model.eval().requires_grad_(False)
    params: list[nn.Parameter] = []
    for block in top_blocks(backbone, n_blocks):
        block.requires_grad_(True)
        params.extend(block.parameters())
    return params


def _train_mode(backbone: Backbone, n_blocks: int) -> None:
    backbone.model.eval()  # frozen part keeps its BatchNorm statistics
    for block in top_blocks(backbone, n_blocks):
        block.train()


def finetune_backbone(
    config: Config,
    train_paths: list[Path],
    train_labels: list[str],
    train_weights: np.ndarray,
    val_paths: list[Path],
    val_labels: list[str],
    pretrained: bool = True,
    on_epoch: EpochCallback | None = None,
) -> FinetuneResult:
    """Fine-tune the configured backbone; returns the best weights and the training log."""
    t = config.training
    start = time.perf_counter()
    backbone = load_backbone(
        config.model.backbone, config.model.image_size, config.model.device, pretrained=pretrained
    )
    device = backbone.device
    categories = sorted(set(train_labels))
    pos = {c: i for i, c in enumerate(categories)}

    counts = np.bincount([pos[c] for c in train_labels], minlength=len(categories)).astype(np.float32)
    class_weight = torch.tensor(counts.sum() / (len(categories) * np.maximum(counts, 1)), device=device)

    workers = t.num_workers
    train_ds = ImageListDataset(
        train_paths, [pos[c] for c in train_labels], train_weights, build_train_transform(backbone.preprocess)
    )
    val_ds = ImageListDataset(
        val_paths, [pos.get(c, -1) for c in val_labels], np.ones(len(val_paths)), build_transform(backbone.preprocess)
    )
    pin = device.type == "cuda"
    train_dl = DataLoader(train_ds, batch_size=t.batch_size, shuffle=True, num_workers=workers,
                          pin_memory=pin, persistent_workers=workers > 0)
    val_dl = DataLoader(val_ds, batch_size=t.batch_size, shuffle=False, num_workers=workers, pin_memory=pin)

    backbone_params = _set_trainable(backbone, t.unfreeze_blocks)
    model = _Classifier(backbone, len(categories)).to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.head.parameters(), "lr": t.lr_head},
            {"params": backbone_params, "lr": t.lr_backbone},
        ],
        weight_decay=1e-4,
    )
    use_amp = t.mixed_precision and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = nn.CrossEntropyLoss(weight=class_weight, reduction="none")

    result = FinetuneResult(backbone_state={}, device=str(device))
    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in backbone.model.state_dict().items()})
    best_acc, since_best = -1.0, 0
    for epoch in range(1, t.epochs + 1):
        epoch_start = time.perf_counter()
        _train_mode(backbone, t.unfreeze_blocks)
        model.head.train()
        total, n = 0.0, 0
        for x, y, w in train_dl:
            x, y, w = x.to(device, non_blocking=True), y.to(device), w.to(device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = (loss_fn(model(x), y) * w).mean()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.detach()) * len(y)
            n += len(y)

        model.eval()
        correct = seen = 0
        with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            for x, y, _ in val_dl:
                pred = model(x.to(device)).argmax(dim=1).cpu()
                correct += int((pred == y).sum())
                seen += len(y)
        val_acc = correct / seen if seen else 0.0
        row = {
            "epoch": epoch,
            "train_loss": total / max(n, 1),
            "val_accuracy": val_acc,
            "seconds": time.perf_counter() - epoch_start,
        }
        result.history.append(row)
        if on_epoch is not None:
            on_epoch(row)

        if val_acc > best_acc:
            best_acc, since_best, result.best_epoch = val_acc, 0, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in backbone.model.state_dict().items()}
        else:
            since_best += 1
            if since_best >= t.early_stopping_patience:
                result.stopped_early = epoch < t.epochs
                break

    result.backbone_state = best_state
    result.best_val_accuracy = max(best_acc, 0.0)
    result.seconds = time.perf_counter() - start
    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result
