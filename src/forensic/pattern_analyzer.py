"""
Pattern Analyzer (Micro-pattern / FFT)

Provides lightweight frequency-domain analysis useful for:
- scan-line detection (horizontal banding)
- halftone / periodic pattern heuristics (printer-like dots)

These are *signals*, not proof. Use in combination with other checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional
import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PatternAnalysis:
    signals: Dict[str, Any]
    warnings: list[str]

    def to_dict(self) -> Dict[str, Any]:
        return {"signals": self.signals, "warnings": self.warnings}


class PatternAnalyzer:
    def __init__(self):
        pass

    @staticmethod
    def _to_gray(image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image

    def analyze(self, image: np.ndarray) -> PatternAnalysis:
        gray = self._to_gray(image)
        warnings: list[str] = []
        signals: Dict[str, Any] = {}

        # Normalize
        g = gray.astype(np.float32)
        g = (g - g.mean()) / (g.std() + 1e-6)

        # FFT magnitude
        f = np.fft.fft2(g)
        fshift = np.fft.fftshift(f)
        mag = np.log1p(np.abs(fshift))

        # Scan-line heuristic: energy concentrated in horizontal frequencies
        # Sum magnitude across columns/rows
        row_energy = mag.mean(axis=1)
        col_energy = mag.mean(axis=0)

        # Remove DC band around center
        h, w = mag.shape
        cy, cx = h // 2, w // 2
        band = max(3, min(h, w) // 50)
        row_energy2 = row_energy.copy()
        col_energy2 = col_energy.copy()
        row_energy2[cy - band : cy + band + 1] = row_energy2.mean()
        col_energy2[cx - band : cx + band + 1] = col_energy2.mean()

        row_peak = float(row_energy2.max() / (row_energy2.mean() + 1e-6))
        col_peak = float(col_energy2.max() / (col_energy2.mean() + 1e-6))

        # If horizontal scan lines exist, row_peak tends to be larger.
        scanline_score = row_peak / (col_peak + 1e-6)

        signals["fft_row_peak_ratio"] = row_peak
        signals["fft_col_peak_ratio"] = col_peak
        signals["scanline_score"] = float(scanline_score)
        signals["scanlines_suspected"] = bool(scanline_score > 1.25)
        if signals["scanlines_suspected"]:
            warnings.append("scanlines_suspected (weak_signal)")

        # Halftone / periodicity heuristic: many strong peaks away from center
        # Count pixels above high percentile, excluding center band.
        thresh = np.percentile(mag, 99.5)
        mask = mag > thresh
        mask[cy - band : cy + band + 1, cx - band : cx + band + 1] = False
        strong_peaks = int(mask.sum())

        signals["strong_fft_peaks_count"] = strong_peaks
        signals["halftone_suspected"] = bool(strong_peaks > 200)
        if signals["halftone_suspected"]:
            warnings.append("halftone_or_periodic_pattern_suspected (weak_signal)")

        return PatternAnalysis(signals=signals, warnings=warnings)

