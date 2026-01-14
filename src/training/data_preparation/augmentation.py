"""
Augmentation utilities (torchvision transforms).

We keep augmentations conservative for documents:
- small rotation
- mild brightness/contrast
- mild perspective jitter
"""

from __future__ import annotations

from typing import Optional

from torchvision import transforms


def build_train_transforms(image_size: int = 384) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomApply([transforms.ColorJitter(brightness=0.15, contrast=0.15)], p=0.7),
            transforms.RandomRotation(degrees=3),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def build_eval_transforms(image_size: int = 384) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

