"""
Trainer Base

Defines a minimal interface for training jobs and shared utilities.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class TrainConfig:
    epochs: int = 5
    batch_size: int = 16
    learning_rate: float = 3e-4
    image_size: int = 384
    device: Optional[str] = None  # "cpu" | "cuda" | "mps" | None(auto)


class TrainerBase:
    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg

    def train(self) -> Dict[str, Any]:
        raise NotImplementedError

    def evaluate(self) -> Dict[str, Any]:
        raise NotImplementedError

