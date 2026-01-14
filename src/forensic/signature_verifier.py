"""
Signature Verifier (presence / metadata)

Real cryptographic signature verification in PDFs is complex and often depends on
PKCS#7 parsing and trust chain validation. Here we implement:
- detection of signature fields in AcroForm (/Sig)
- detection of /ByteRange (strong indicator of signed content)
- basic listing of signature dictionaries when possible

This is useful for *reporting and routing*; for full verification you can extend later.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import logging

import PyPDF2

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SignatureAnalysis:
    signed: bool
    signals: Dict[str, Any]
    warnings: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {"signed": self.signed, "signals": self.signals, "warnings": self.warnings}


class SignatureVerifier:
    def analyze(self, pdf_path: Union[str, Path]) -> SignatureAnalysis:
        path = Path(pdf_path)
        if not path.exists():
            return SignatureAnalysis(signed=False, signals={"file_not_found": True}, warnings=["file_not_found"])

        warnings: List[str] = []
        signals: Dict[str, Any] = {"path": str(path)}

        try:
            reader = PyPDF2.PdfReader(str(path))
        except Exception as e:
            return SignatureAnalysis(signed=False, signals={"pdf_read_failed": True, "error": str(e)}, warnings=["pdf_read_failed"])

        # Basic scan for signature fields
        sig_fields = []
        try:
            root = reader.trailer.get("/Root", {})
            acro = root.get("/AcroForm", None) if isinstance(root, dict) else None
            fields = []
            if acro and isinstance(acro, dict):
                fields = acro.get("/Fields", []) or []

            for fref in fields:
                try:
                    field = fref.get_object() if hasattr(fref, "get_object") else fref
                    ft = field.get("/FT")
                    if ft == "/Sig":
                        sig_fields.append(field)
                except Exception:
                    continue
        except Exception as e:
            warnings.append(f"acroform_parse_failed: {e}")

        # ByteRange detection (common signature marker)
        has_byte_range = False
        try:
            # Heuristic: search raw objects for /ByteRange
            # PyPDF2 doesn't easily expose raw xref streams; so scan page objects + trailer objects.
            for page in reader.pages:
                _ = page  # access triggers parsing
            # Attempt to iterate xref objects if available
            if hasattr(reader, "xref"):
                pass
        except Exception:
            pass

        # Cheaper heuristic: open bytes and look for "/ByteRange"
        try:
            data = path.read_bytes()
            has_byte_range = b"/ByteRange" in data
        except Exception as e:
            warnings.append(f"byte_scan_failed: {e}")

        signed = bool(sig_fields) or bool(has_byte_range)
        signals["sig_field_count"] = len(sig_fields)
        signals["has_byte_range_marker"] = has_byte_range

        if signed and not sig_fields and has_byte_range:
            warnings.append("byte_range_present_but_sig_fields_not_parsed (weak_signal)")

        # Extract small metadata from signature fields when present
        sig_meta = []
        for f in sig_fields[:5]:
            try:
                v = f.get("/V")
                vobj = v.get_object() if hasattr(v, "get_object") else v
                if isinstance(vobj, dict):
                    sig_meta.append(
                        {
                            "type": str(vobj.get("/Type")),
                            "filter": str(vobj.get("/Filter")),
                            "subfilter": str(vobj.get("/SubFilter")),
                            "name": str(vobj.get("/Name")),
                            "reason": str(vobj.get("/Reason")),
                            "location": str(vobj.get("/Location")),
                            "m": str(vobj.get("/M")),
                            "has_byte_range": "/ByteRange" in vobj,
                        }
                    )
            except Exception:
                continue

        signals["signature_metadata_samples"] = sig_meta

        return SignatureAnalysis(signed=signed, signals=signals, warnings=warnings)

