"""
PDF Analyzer

Best-effort PDF structure + layer-like analysis using PyMuPDF (fitz):
- page counts, metadata
- text blocks and image objects count
- detect overlapping text spans (possible overwriting)
- basic font/name/color variety signals

This is not a cryptographic integrity check; use signature checks separately.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import logging

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)


def _bbox_overlap(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float], eps: float = 0.0) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return not (ax2 < bx1 - eps or bx2 < ax1 - eps or ay2 < by1 - eps or by2 < ay1 - eps)


@dataclass(frozen=True)
class PdfAnalysis:
    info: Dict[str, Any]
    per_page: List[Dict[str, Any]]
    warnings: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {"info": self.info, "per_page": self.per_page, "warnings": self.warnings}


class PDFAnalyzer:
    def analyze(self, pdf_path: Union[str, Path], max_pages: int = 10) -> PdfAnalysis:
        path = Path(pdf_path)
        warnings: List[str] = []

        if not path.exists():
            return PdfAnalysis(info={"file_not_found": True, "path": str(path)}, per_page=[], warnings=["file_not_found"])

        doc = fitz.open(str(path))
        try:
            info = {
                "path": str(path),
                "page_count": len(doc),
                "metadata": doc.metadata or {},
                "is_encrypted": bool(doc.is_encrypted),
                "is_pdf": bool(doc.is_pdf),
            }

            per_page: List[Dict[str, Any]] = []
            pages_to_scan = min(len(doc), int(max_pages))

            for pno in range(pages_to_scan):
                page = doc[pno]
                text_dict = page.get_text("dict")
                img_list = page.get_images(full=True) or []

                spans = []
                fonts = set()
                colors = set()
                for block in text_dict.get("blocks", []):
                    for line in block.get("lines", []) or []:
                        for span in line.get("spans", []) or []:
                            bbox = span.get("bbox")
                            if bbox and len(bbox) == 4:
                                spans.append(
                                    {
                                        "text": span.get("text", ""),
                                        "bbox": tuple(bbox),
                                        "size": span.get("size"),
                                        "font": span.get("font"),
                                        "color": span.get("color"),
                                    }
                                )
                                if span.get("font"):
                                    fonts.add(span["font"])
                                if span.get("color") is not None:
                                    colors.add(span["color"])

                # Overlap detection (O(n^2) capped)
                overlaps = 0
                checked = 0
                limit = 1500  # cap for speed
                for i in range(len(spans)):
                    if checked >= limit:
                        break
                    bi = spans[i]["bbox"]
                    for j in range(i + 1, len(spans)):
                        if checked >= limit:
                            break
                        bj = spans[j]["bbox"]
                        checked += 1
                        if _bbox_overlap(bi, bj, eps=0.5):
                            overlaps += 1

                suspicious_overwrite = overlaps > 50 and len(spans) > 100
                if suspicious_overwrite:
                    warnings.append(f"page_{pno+1}: overlapping_text_spans_suspected")

                per_page.append(
                    {
                        "page": pno + 1,
                        "text_blocks": len(text_dict.get("blocks", [])),
                        "text_spans": len(spans),
                        "images": len(img_list),
                        "unique_fonts": len(fonts),
                        "unique_colors": len(colors),
                        "overlap_pairs_count": overlaps,
                        "overwrite_suspected": suspicious_overwrite,
                    }
                )

            if len(doc) > pages_to_scan:
                info["note"] = f"scanned_first_{pages_to_scan}_pages_only"

            return PdfAnalysis(info=info, per_page=per_page, warnings=warnings)
        finally:
            doc.close()

