"""
Verification Pipeline (Module 11)

End-to-end orchestration for:
- input handling (PDF/image)
- preprocessing
- quality assessment
- document classification
- extraction (fields, images)
- QR decode + Aadhaar XML parsing
- forensics (EXIF, pattern, tamper, PDF analysis, signature presence)
- scoring + report

Output: JSON-friendly dict (ready for API responses / persistence).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Union, List
import logging

import yaml
import numpy as np

from src.preprocessing import PDFHandler, ImageHandler
from src.quality import QualityAnalyzer
from src.classification import DocumentClassifier
from src.extraction import TextExtractor, ImageExtractor, QRExtractor
from src.forensic import ExifAnalyzer, PatternAnalyzer, TamperingDetector, PDFAnalyzer, SignatureVerifier
from src.scoring import ScoreCalculator, ReportGenerator

logger = logging.getLogger(__name__)


def _load_yaml(path: Union[str, Path]) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    with open(p, "r") as f:
        data = yaml.safe_load(f)
    return data or {}


@dataclass
class VerificationPipeline:
    """
    Pipeline object configured via config files.
    """

    config_path: str = "config/config.yaml"
    templates_path: str = "config/document_templates.yaml"

    def __post_init__(self):
        self.config = _load_yaml(self.config_path)
        self.templates = _load_yaml(self.templates_path)

        pipeline_cfg = (self.config.get("pipeline") or {}) if isinstance(self.config, dict) else {}
        self.enabled = set(pipeline_cfg.get("enable_modules", []) or [])

        # Instantiate common components
        self.pdf_handler = PDFHandler(dpi=300)
        self.image_handler = ImageHandler(target_dpi=300)

        qcfg = pipeline_cfg.get("quality", {}) or {}
        self.quality_analyzer = QualityAnalyzer(
            min_dpi=int(qcfg.get("min_dpi", 300)),
            max_blur_threshold=float(qcfg.get("max_blur_threshold", 100)),
            brightness_range=tuple(qcfg.get("brightness_range", [0.4, 0.6])),
            min_contrast=float(qcfg.get("min_contrast", 0.3)),
            max_skew_angle=float((qcfg.get("skew", {}) or {}).get("max_angle", 2)),
        )

        self.classifier = DocumentClassifier(config_path=self.templates_path)
        # Optional: enable MLflow-trained classifier if configured
        try:
            mlcfg = (self.config.get("mlflow") or {}) if isinstance(self.config, dict) else {}
            mcfg = (self.config.get("model") or {}) if isinstance(self.config, dict) else {}
            use_ml = bool(mcfg.get("use_mlflow_classifier", False))
            if use_ml:
                self.classifier.enable_mlflow_classifier(
                    tracking_uri=str(mlcfg.get("tracking_uri", "file://./mlruns")),
                    model_name=str(mcfg.get("registry_model_name", "DocumentClassifier")),
                    stage=str(mcfg.get("registry_stage", "Production")),
                    image_size=int(mcfg.get("image_size", 384)),
                    device=mcfg.get("device"),
                )
        except Exception:
            pass
        self.text_extractor = TextExtractor(use_easyocr=True)
        self.image_extractor = ImageExtractor()
        self.qr_extractor = QRExtractor(enable_pyzbar=True)

        fcfg = pipeline_cfg.get("forensic", {}) or {}
        self.enable_exif = bool(fcfg.get("enable_exif_check", True))
        self.enable_pattern = bool(fcfg.get("enable_pattern_analysis", True))
        self.enable_pdf = bool(fcfg.get("enable_pdf_analysis", True))
        self.enable_tamper = bool(fcfg.get("enable_tampering_detection", True))

        self.exif_analyzer = ExifAnalyzer()
        self.pattern_analyzer = PatternAnalyzer()
        self.tamper_detector = TamperingDetector()
        self.pdf_analyzer = PDFAnalyzer()
        self.signature_verifier = SignatureVerifier()

        sw = (pipeline_cfg.get("scoring", {}) or {}).get("weights", {}) or {}
        self.score_calculator = ScoreCalculator(scoring_weights=sw)
        self.report_generator = ReportGenerator()

    def verify_file(self, file_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Main entrypoint: verify an image or PDF on disk.
        """
        path = Path(file_path)
        input_meta: Dict[str, Any] = {
            "path": str(path),
            "suffix": path.suffix.lower(),
            "exists": path.exists(),
        }
        if not path.exists():
            sb = self.score_calculator.compute(quality_result=None, required_fields=[], extracted_fields={}).to_dict()
            return self.report_generator.build(
                document_type="unknown",
                score_breakdown=sb,
                input_meta=input_meta,
                warnings=["file_not_found"],
                recommendations=["Provide a valid file path"],
            ).to_dict()

        suffix = path.suffix.lower()
        if suffix == ".pdf":
            return self._verify_pdf(path)
        return self._verify_image(path)

    def _verify_pdf(self, pdf_path: Path) -> Dict[str, Any]:
        input_meta: Dict[str, Any] = {
            "path": str(pdf_path),
            "type": "pdf",
        }

        # 1) PDF forensic analysis (structure + signature presence)
        forensic_pdf = {}
        signature = {}
        if "forensic" in self.enabled and self.enable_pdf:
            pdf_analysis = self.pdf_analyzer.analyze(pdf_path).to_dict()
            forensic_pdf["pdf"] = pdf_analysis
        if "forensic" in self.enabled:
            signature = self.signature_verifier.analyze(pdf_path).to_dict()

        # 2) Render first page for image-based pipeline
        images = self.pdf_handler.pdf_to_images(str(pdf_path), dpi=300)
        first = images[0]
        img_bgr = self.image_handler.pil_to_cv2(first)

        # 3) Reuse image path pipeline logic but attach pdf forensic/signature
        rep = self._verify_image_array(img_bgr, input_meta=input_meta, file_path=pdf_path)
        rep["modules"]["forensic"].update(forensic_pdf)
        rep["modules"]["signature"] = signature or rep["modules"].get("signature", {})
        return rep

    def _verify_image(self, image_path: Path) -> Dict[str, Any]:
        img_bgr = self.image_handler.load_image(image_path)
        return self._verify_image_array(img_bgr, input_meta={"path": str(image_path), "type": "image"}, file_path=image_path)

    def _verify_image_array(self, img_bgr: np.ndarray, input_meta: Dict[str, Any], file_path: Optional[Path] = None) -> Dict[str, Any]:
        # 1) Preprocess / normalize
        if "preprocessing" in self.enabled:
            img_norm = self.image_handler.normalize_image(img_bgr, correct_skew=True, enhance_contrast=True)
        else:
            img_norm = img_bgr

        # 2) Quality
        quality = {}
        if "quality" in self.enabled:
            quality = self.quality_analyzer.analyze(img_norm, dpi=None)

        # 3) Classification
        classification = {}
        doc_type = "unknown"
        if "classification" in self.enabled:
            classification = self.classifier.classify(img_norm)
            doc_type = classification.get("document_type", "unknown") or "unknown"

        # 4) Extraction (document handler + text/fields)
        extraction: Dict[str, Any] = {}
        validation: Dict[str, Any] = {}
        required_fields: List[str] = []
        extracted_fields: Dict[str, Any] = {}

        if "extraction" in self.enabled:
            handler = self.classifier.get_handler(doc_type) if doc_type != "unknown" else None
            if handler:
                extracted_fields = handler.extract_fields(img_norm)
                required_fields = handler.get_required_fields()
                validation = handler.validate(extracted_fields)
                extraction = {
                    "fields": {k: v for k, v in extracted_fields.items() if k not in ("photo",)},  # keep light
                    "has_photo": "photo" in extracted_fields and extracted_fields["photo"] is not None,
                    "validation": validation,
                }

            # Also do OCR field extraction from template patterns (useful even if handler is minimal)
            # If handler exists, this serves as a cross-check.
            templates_docs = (self.templates.get("documents") or {}) if isinstance(self.templates, dict) else {}
            tmpl = templates_docs.get(doc_type, {}) if isinstance(templates_docs, dict) else {}
            patterns = (tmpl.get("field_patterns") or {}) if isinstance(tmpl, dict) else {}
            if patterns:
                ocr_fields = self.text_extractor.extract_fields(img_norm, patterns)
                extraction["ocr"] = {
                    "engine": ocr_fields.get("extraction_result", {}).get("engine"),
                    "confidence": ocr_fields.get("extraction_result", {}).get("confidence"),
                    "fields": ocr_fields.get("fields", {}),
                    "errors": ocr_fields.get("errors", []),
                }

        # 5) QR decode + Aadhaar XML parse
        qr_module: Dict[str, Any] = {}
        if "extraction" in self.enabled:
            decoded = [d.to_dict() for d in self.qr_extractor.decode(img_norm)]
            qr_module["decoded"] = decoded
            if decoded:
                first_qr = next((d for d in decoded if d.get("symbology") == "QRCODE"), decoded[0])
                qr_text = first_qr.get("data", "")
                qr_module["aadhaar_xml"] = QRExtractor.parse_aadhaar_qr_xml(qr_text)

        # 6) Forensics (image-based)
        forensic: Dict[str, Any] = {}
        if "forensic" in self.enabled:
            if self.enable_exif and file_path and file_path.suffix.lower() != ".pdf":
                forensic["exif"] = self.exif_analyzer.analyze(file_path).to_dict()
            if self.enable_pattern:
                forensic["pattern"] = self.pattern_analyzer.analyze(img_norm).to_dict()
            if self.enable_tamper:
                tam = self.tamper_detector.analyze(img_norm).to_dict()
                # drop heavy ela_image if any present (we already exclude it)
                forensic["tampering"] = tam

        # Signature (image files generally no; left empty here)
        signature: Dict[str, Any] = {}

        # 7) Score
        sb = self.score_calculator.compute(
            quality_result=quality,
            document_type=doc_type,
            required_fields=required_fields if required_fields else None,
            extracted_fields=extracted_fields if extracted_fields else None,
            validation_result=validation if validation else None,
            qr_result=qr_module if qr_module else None,
            forensic_result=forensic if forensic else None,
            signature_result=signature if signature else None,
        ).to_dict()

        # Merge warnings/recommendations across modules
        warnings: List[str] = []
        recommendations: List[str] = []
        if quality:
            warnings.extend(quality.get("warnings", []) or [])
            recommendations.extend(quality.get("recommendations", []) or [])
        if validation:
            warnings.extend(validation.get("warnings", []) or [])
        if forensic:
            # Flatten forensic warnings if present
            for k, v in forensic.items():
                if isinstance(v, dict) and "warnings" in v:
                    warnings.extend(v.get("warnings", []) or [])
        if not decoded:
            warnings.append("no_qr_detected (if_expected)")

        report = self.report_generator.build(
            document_type=doc_type,
            score_breakdown=sb,
            input_meta=input_meta,
            quality=quality,
            classification=classification,
            extraction=extraction,
            qr=qr_module,
            forensic=forensic,
            signature=signature,
            warnings=warnings,
            recommendations=recommendations,
        ).to_dict()

        return report

