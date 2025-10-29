import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch.utils.data import TensorDataset


def load_split(
        dataset_dir: Path,
        split: str
) -> TensorDataset:
    features_path = dataset_dir / f"{split}X_4ms.npy"
    labels_path = dataset_dir / f"{split}Y_4ms.npy"

    if not features_path.exists() or not labels_path.exists():
        raise FileNotFoundError(f"Missing processed arrays for split '{split}' in {dataset_dir}")

    features = np.load(features_path.as_posix())
    labels = np.load(labels_path.as_posix())

    inputs = torch.from_numpy(features).to(torch.float32)
    targets = torch.from_numpy(labels).to(torch.long)

    return TensorDataset(inputs, targets)


def load_metadata(dataset_dir: Path) -> dict:
    metadata_path = dataset_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing metadata.json in {dataset_dir}")

    with metadata_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def apply_seq_loss(
        criterion: torch.nn.Module,
        outputs: torch.Tensor,
        target: torch.Tensor,
        scale_func: Callable[[int], float] = None
) -> torch.Tensor:
    sequence_length = outputs.shape[0]

    if isinstance(criterion, torch.nn.NLLLoss):
        log_softmax = torch.nn.LogSoftmax(dim=2)
        out = log_softmax(outputs)
    else:
        out = outputs

    loss = 0
    if scale_func is None:
        for t in range(sequence_length):
            loss = loss + criterion(out[t], target)
    else:
        for t in range(sequence_length):
            loss = loss + scale_func(t) + criterion(out[t], target)

    return loss


def count_correct_predictions(predictions: torch.Tensor, labels: torch.Tensor) -> int:
    return predictions.argmax(dim=1).eq(labels).sum().item()


class PerformanceCounter:
    def __init__(self) -> None:
        self.start_time = 0.0

    def reset(self) -> None:
        self.start_time = time.perf_counter()

    def time(self) -> float:
        current_time = time.perf_counter()
        return current_time - self.start_time
