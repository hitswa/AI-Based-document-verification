"""
QR/Barcode Extraction Module

- QR codes: uses OpenCV's QRCodeDetector (no extra system dependency)
- Barcodes: optionally uses pyzbar if available (may require system zbar on some OSes)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import logging
import re
import xml.etree.ElementTree as ET

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CodeDetection:
    """A single decoded QR/barcode."""

    symbology: str  # e.g. "QRCODE", "CODE128"
    data: str
    bbox_xyxy: Optional[Tuple[int, int, int, int]] = None
    polygon: Optional[List[Tuple[float, float]]] = None
    method: str = "opencv"  # "opencv" | "pyzbar"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbology": self.symbology,
            "data": self.data,
            "bbox_xyxy": self.bbox_xyxy,
            "polygon": self.polygon,
            "method": self.method,
        }


class QRExtractor:
    """
    Extract QR codes and (optionally) barcodes from images.
    """

    def __init__(self, enable_pyzbar: bool = True):
        self.enable_pyzbar = enable_pyzbar
        self._qr_detector = cv2.QRCodeDetector()

        self._pyzbar_available = False
        self._pyzbar_decode = None
        if enable_pyzbar:
            try:
                from pyzbar.pyzbar import decode as _decode  # type: ignore

                self._pyzbar_available = True
                self._pyzbar_decode = _decode
            except Exception as e:
                # On macOS, pyzbar may require `zbar` system lib. Keep optional.
                logger.info(f"pyzbar not available (barcode decode disabled): {e}")

    def decode(self, image: np.ndarray) -> List[CodeDetection]:
        """
        Decode codes (QR first via OpenCV; then barcodes via pyzbar if enabled).
        """
        detections: List[CodeDetection] = []

        # Ensure grayscale for OpenCV detector
        gray = image
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # OpenCV: try multi then single
        try:
            ok, decoded_infos, points, _ = self._qr_detector.detectAndDecodeMulti(gray)
            if ok and decoded_infos:
                for i, data in enumerate(decoded_infos):
                    if not data:
                        continue
                    poly = None
                    bbox = None
                    if points is not None and len(points) > i and points[i] is not None:
                        pts = points[i].reshape(-1, 2)
                        poly = [(float(x), float(y)) for x, y in pts]
                        xs = pts[:, 0]
                        ys = pts[:, 1]
                        bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
                    detections.append(
                        CodeDetection(
                            symbology="QRCODE",
                            data=data,
                            bbox_xyxy=bbox,
                            polygon=poly,
                            method="opencv",
                        )
                    )
        except Exception as e:
            logger.debug(f"OpenCV detectAndDecodeMulti failed: {e}")

        if not detections:
            try:
                data, pts, _ = self._qr_detector.detectAndDecode(gray)
                if data:
                    poly = None
                    bbox = None
                    if pts is not None:
                        pts2 = pts.reshape(-1, 2)
                        poly = [(float(x), float(y)) for x, y in pts2]
                        xs = pts2[:, 0]
                        ys = pts2[:, 1]
                        bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
                    detections.append(
                        CodeDetection(
                            symbology="QRCODE",
                            data=data,
                            bbox_xyxy=bbox,
                            polygon=poly,
                            method="opencv",
                        )
                    )
            except Exception as e:
                logger.debug(f"OpenCV detectAndDecode failed: {e}")

        # Optional: pyzbar for barcodes (and QR as well; we skip duplicates)
        if self._pyzbar_available and self._pyzbar_decode is not None:
            try:
                pyz = self._pyzbar_decode(gray)
                existing_payloads = {(d.symbology, d.data) for d in detections}
                for z in pyz:
                    sym = getattr(z, "type", "UNKNOWN")
                    data_bytes = getattr(z, "data", b"") or b""
                    try:
                        data_str = data_bytes.decode("utf-8", errors="replace")
                    except Exception:
                        data_str = str(data_bytes)

                    if (sym, data_str) in existing_payloads:
                        continue

                    rect = getattr(z, "rect", None)
                    bbox = None
                    if rect is not None:
                        bbox = (int(rect.left), int(rect.top), int(rect.left + rect.width), int(rect.top + rect.height))

                    poly = None
                    polygon = getattr(z, "polygon", None)
                    if polygon:
                        poly = [(float(p.x), float(p.y)) for p in polygon]

                    detections.append(
                        CodeDetection(
                            symbology=sym,
                            data=data_str,
                            bbox_xyxy=bbox,
                            polygon=poly,
                            method="pyzbar",
                        )
                    )
            except Exception as e:
                logger.info(f"pyzbar decode failed (continuing without barcodes): {e}")

        return detections

    @staticmethod
    def verify_position(
        detection: CodeDetection,
        expected_bbox_xyxy: Tuple[int, int, int, int],
        tolerance_px: int = 15,
    ) -> Dict[str, Any]:
        """
        Check if a detected code is roughly where we expect it.
        """
        if detection.bbox_xyxy is None:
            return {"is_valid": False, "reason": "no_bbox"}

        x1, y1, x2, y2 = detection.bbox_xyxy
        ex1, ey1, ex2, ey2 = expected_bbox_xyxy

        deltas = {
            "dx1": x1 - ex1,
            "dy1": y1 - ey1,
            "dx2": x2 - ex2,
            "dy2": y2 - ey2,
        }
        is_valid = all(abs(v) <= tolerance_px for v in deltas.values())
        return {"is_valid": is_valid, "deltas": deltas, "tolerance_px": tolerance_px}

    @staticmethod
    def parse_aadhaar_qr_xml(qr_text: str) -> Dict[str, Any]:
        """
        Aadhaar QR commonly encodes XML (offline eKYC style).

        Returns best-effort parsed fields (uid, name, dob/yob, gender, etc.).
        """
        qr_text = (qr_text or "").strip()
        if not qr_text:
            return {"is_xml": False, "error": "empty"}

        # Some QR payloads contain leading/trailing noise; try to isolate XML.
        m = re.search(r"(<\?xml[\s\S]*?>\s*)?<[^>]+[\s\S]*?>", qr_text)
        candidate = qr_text[m.start() :] if m else qr_text

        try:
            root = ET.fromstring(candidate)
        except Exception as e:
            return {"is_xml": False, "error": f"xml_parse_failed: {e}"}

        attrs = {k.lower(): v for k, v in root.attrib.items()}
        out = {
            "is_xml": True,
            "root_tag": root.tag,
            "attributes": root.attrib,
            "uid": attrs.get("uid") or attrs.get("uidai") or attrs.get("aadhaar"),
            "name": attrs.get("name"),
            "dob": attrs.get("dob"),
            "yob": attrs.get("yob"),
            "gender": attrs.get("gender") or attrs.get("g"),
        }
        return out

