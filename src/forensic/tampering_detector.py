"""
Tampering Detector

Implements lightweight, explainable tamper signals:
- ELA (Error Level Analysis) for JPEG-like recompression inconsistencies
- Copy-move heuristic using ORB keypoints + clustering of matched offsets

These outputs are signals to be combined with other modules for scoring.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import io
import logging

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TamperAnalysis:
    signals: Dict[str, Any]
    warnings: list[str]

    def to_dict(self) -> Dict[str, Any]:
        return {"signals": self.signals, "warnings": self.warnings}


class TamperingDetector:
    def __init__(self):
        pass

    @staticmethod
    def _to_rgb(image_bgr: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    def ela(self, image_bgr: np.ndarray, jpeg_quality: int = 95) -> Dict[str, Any]:
        """
        Error Level Analysis:
        - Recompress to JPEG at given quality
        - Compute absolute difference
        Returns summary stats + an 8-bit ELA heatmap image (numpy).
        """
        rgb = self._to_rgb(image_bgr)
        pil = Image.fromarray(rgb)

        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=int(jpeg_quality))
        buf.seek(0)
        recompressed = Image.open(buf).convert("RGB")

        orig = rgb.astype(np.float32)
        rec = np.array(recompressed).astype(np.float32)

        diff = np.abs(orig - rec)
        maxv = float(diff.max()) if diff.size else 0.0
        if maxv <= 0:
            ela_img = np.zeros_like(rgb, dtype=np.uint8)
        else:
            ela_img = (diff / maxv * 255.0).clip(0, 255).astype(np.uint8)

        # summary stats
        mean = float(diff.mean()) if diff.size else 0.0
        p95 = float(np.percentile(diff, 95)) if diff.size else 0.0
        p99 = float(np.percentile(diff, 99)) if diff.size else 0.0

        # heuristic: if tail is strong, edited areas may exist (weak)
        suspected = bool(p99 > 25.0 and p99 > (mean * 6.0 + 1e-6))

        return {
            "jpeg_quality": int(jpeg_quality),
            "diff_mean": mean,
            "diff_p95": p95,
            "diff_p99": p99,
            "suspected": suspected,
            "ela_image": ela_img,  # caller may persist/encode if needed
        }

    def copy_move_orb(self, image_bgr: np.ndarray, max_features: int = 2000) -> Dict[str, Any]:
        """
        Copy-move heuristic:
        - Extract ORB keypoints/descriptors
        - Match descriptors
        - Look for repeated translation vectors (dx, dy) among matches
        """
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        orb = cv2.ORB_create(nfeatures=int(max_features))
        kps, des = orb.detectAndCompute(gray, None)

        if des is None or not kps:
            return {
                "suspected": False,
                "reason": "no_features",
                "keypoints": 0,
                "matches": 0,
            }

        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(des, des)
        # Remove self matches and very small distances
        filtered = [m for m in matches if m.queryIdx != m.trainIdx and m.distance < 40]

        if len(filtered) < 20:
            return {
                "suspected": False,
                "reason": "too_few_matches",
                "keypoints": len(kps),
                "matches": len(filtered),
            }

        # Compute translation vectors for matches
        vecs = []
        for m in filtered:
            p1 = kps[m.queryIdx].pt
            p2 = kps[m.trainIdx].pt
            dx = p2[0] - p1[0]
            dy = p2[1] - p1[1]
            # Quantize to bin translations
            vecs.append((int(round(dx / 5.0)), int(round(dy / 5.0))))

        # Count most common vectors
        from collections import Counter

        c = Counter(vecs)
        (best_vec, best_count) = c.most_common(1)[0]

        # Heuristic: if one translation repeats many times => possible copy-move
        suspected = bool(best_count >= 30)
        return {
            "suspected": suspected,
            "keypoints": len(kps),
            "matches": len(filtered),
            "top_translation_bin": {"dx_bin": best_vec[0], "dy_bin": best_vec[1], "count": best_count},
            "unique_translation_bins": len(c),
        }

    def analyze(self, image_bgr: np.ndarray) -> TamperAnalysis:
        warnings: list[str] = []
        signals: Dict[str, Any] = {}

        ela_res = self.ela(image_bgr)
        # Do not include raw ELA image by default in signals (keeps JSON report light)
        ela_img = ela_res.pop("ela_image", None)
        signals["ela"] = ela_res
        if ela_res.get("suspected"):
            warnings.append("ela_suspected (weak_signal)")

        cm = self.copy_move_orb(image_bgr)
        signals["copy_move_orb"] = cm
        if cm.get("suspected"):
            warnings.append("copy_move_suspected (weak_signal)")

        return TamperAnalysis(signals=signals, warnings=warnings)

