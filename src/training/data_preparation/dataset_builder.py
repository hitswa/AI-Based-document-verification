"""
Dataset Builder

Reads training data from:
data/training/<dataset_name>/
  images/
    *.png|*.jpg|*.jpeg
  annotations/
    <same_stem>.json

Annotation JSON (minimal):
{
  "document_type": "aadhaar",
  "label": "aadhaar",              # class label for classification (string)
  "fields": {...},                 # optional
  "quality": {...}                 # optional
}

This module builds a manifest that training code can consume.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import json
import logging

logger = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


@dataclass(frozen=True)
class Sample:
    image_path: str
    annotation_path: Optional[str]
    label: str
    meta: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "image_path": self.image_path,
            "annotation_path": self.annotation_path,
            "label": self.label,
            "meta": self.meta,
        }


@dataclass(frozen=True)
class DatasetManifest:
    name: str
    classes: List[str]
    samples: List[Sample]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "classes": self.classes,
            "samples": [s.to_dict() for s in self.samples],
        }

    def save_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")


class DatasetBuilder:
    def __init__(self, dataset_root: str | Path):
        self.dataset_root = Path(dataset_root)

    def build(self, name: Optional[str] = None) -> DatasetManifest:
        root = self.dataset_root
        images_dir = root / "images"
        ann_dir = root / "annotations"

        if not images_dir.exists():
            raise FileNotFoundError(f"images_dir_not_found: {images_dir}")

        samples: List[Sample] = []
        class_set = set()

        for img_path in sorted(images_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue

            stem = img_path.stem
            ann_path = ann_dir / f"{stem}.json"
            meta: Dict[str, Any] = {}
            label = "unknown"
            ann_ref: Optional[str] = None

            if ann_path.exists():
                ann_ref = str(ann_path)
                try:
                    ann = json.loads(ann_path.read_text(encoding="utf-8"))
                    # label resolution priority:
                    # 1) explicit "label"
                    # 2) "document_type"
                    # 3) folder name
                    label = str(ann.get("label") or ann.get("document_type") or label)
                    meta = ann
                except Exception as e:
                    logger.warning(f"annotation_parse_failed: {ann_path}: {e}")
                    meta = {"annotation_parse_failed": True, "error": str(e)}
                    label = "unknown"
            else:
                # If no annotation, keep unknown (useful for semi-supervised later)
                meta = {"annotation_missing": True}

            class_set.add(label)
            samples.append(
                Sample(
                    image_path=str(img_path),
                    annotation_path=ann_ref,
                    label=label,
                    meta=meta,
                )
            )

        classes = sorted(class_set)
        ds_name = name or root.name
        return DatasetManifest(name=ds_name, classes=classes, samples=samples)

