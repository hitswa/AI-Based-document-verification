"""
EXIF Analyzer

Best-effort metadata / EXIF analysis for images to detect:
- editing software tags
- timestamp anomalies
- missing/stripped EXIF (weak signal)

Note:
- EXIF mostly applies to JPEG/TIFF; PNG typically has little/no EXIF.
- Scanned documents often strip EXIF; absence is not proof of tampering.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Union
import datetime as dt
import logging

from PIL import Image, ExifTags

logger = logging.getLogger(__name__)


def _safe_parse_datetime(value: str) -> Optional[dt.datetime]:
    # Common EXIF datetime format: "YYYY:MM:DD HH:MM:SS"
    if not value:
        return None
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S"):
        try:
            return dt.datetime.strptime(value.strip(), fmt)
        except Exception:
            continue
    return None


@dataclass(frozen=True)
class ExifAnalysis:
    has_exif: bool
    exif: Dict[str, Any]
    warnings: list[str]
    signals: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "has_exif": self.has_exif,
            "exif": self.exif,
            "warnings": self.warnings,
            "signals": self.signals,
        }


class ExifAnalyzer:
    """
    Analyze EXIF metadata from an image file path.
    """

    EDITOR_KEYWORDS = (
        "photoshop",
        "gimp",
        "paint",
        "affinity",
        "pixlr",
        "snapseed",
        "lightroom",
        "canva",
    )

    def analyze(self, image_path: Union[str, Path]) -> ExifAnalysis:
        path = Path(image_path)
        warnings: list[str] = []
        exif_out: Dict[str, Any] = {}
        signals: Dict[str, Any] = {}

        if not path.exists():
            return ExifAnalysis(
                has_exif=False,
                exif={},
                warnings=[f"file_not_found: {path}"],
                signals={"file_not_found": True},
            )

        try:
            with Image.open(path) as img:
                raw_exif = img.getexif()
                if not raw_exif:
                    warnings.append("no_exif_present")
                    return ExifAnalysis(
                        has_exif=False,
                        exif={},
                        warnings=warnings,
                        signals={"no_exif": True},
                    )

                # Map numeric EXIF tags to names
                tag_map = {v: k for k, v in ExifTags.TAGS.items()}
                for tag_id, value in raw_exif.items():
                    tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                    # Keep values JSON-friendly
                    try:
                        if isinstance(value, bytes):
                            value = value.decode("utf-8", errors="replace")
                    except Exception:
                        pass
                    exif_out[tag_name] = value

        except Exception as e:
            return ExifAnalysis(
                has_exif=False,
                exif={},
                warnings=[f"exif_read_failed: {e}"],
                signals={"exif_read_failed": True},
            )

        # Signals: software/editor
        software = str(exif_out.get("Software", "")).strip()
        editor_hit = any(k in software.lower() for k in self.EDITOR_KEYWORDS) if software else False
        if editor_hit:
            warnings.append(f"editing_software_tag: {software}")
        signals["software"] = software or None
        signals["editing_software_detected"] = editor_hit

        # Signals: timestamps
        dt_original = _safe_parse_datetime(str(exif_out.get("DateTimeOriginal", "")).strip())
        dt_digitized = _safe_parse_datetime(str(exif_out.get("DateTimeDigitized", "")).strip())
        dt_modified = _safe_parse_datetime(str(exif_out.get("DateTime", "")).strip())

        signals["datetime_original"] = dt_original.isoformat() if dt_original else None
        signals["datetime_digitized"] = dt_digitized.isoformat() if dt_digitized else None
        signals["datetime_modified"] = dt_modified.isoformat() if dt_modified else None

        if dt_original and dt_modified and dt_modified < dt_original:
            warnings.append("timestamp_anomaly: modified_before_original")
            signals["timestamp_anomaly"] = True
        else:
            signals["timestamp_anomaly"] = False

        # Weak signal: camera info
        make = str(exif_out.get("Make", "")).strip() or None
        model = str(exif_out.get("Model", "")).strip() or None
        signals["camera_make"] = make
        signals["camera_model"] = model
        if not make and not model:
            warnings.append("camera_info_missing (weak_signal)")

        return ExifAnalysis(has_exif=True, exif=exif_out, warnings=warnings, signals=signals)

