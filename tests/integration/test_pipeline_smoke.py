import os
import tempfile

import cv2
import numpy as np
import qrcode

from src.pipeline import VerificationPipeline


def test_pipeline_smoke_png_with_qr():
    # Build a synthetic image with a QR code so we can exercise QR parsing.
    qr = qrcode.make('<PrintLetterBarcodeData uid="123456789012" name="TEST" gender="M" yob="1990" />')
    qr_rgb = np.array(qr.convert("RGB"))
    qr_bgr = cv2.cvtColor(qr_rgb, cv2.COLOR_RGB2BGR)

    canvas = np.full((900, 1300, 3), 255, dtype=np.uint8)
    qh, qw = qr_bgr.shape[:2]
    y1 = canvas.shape[0] - qh - 50
    x1 = canvas.shape[1] - qw - 50
    canvas[y1 : y1 + qh, x1 : x1 + qw] = qr_bgr

    fd, p = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    try:
        assert cv2.imwrite(p, canvas)
        vp = VerificationPipeline()
        report = vp.verify_file(p)
        assert "overall_score" in report
        assert report["modules"]["qr"]["aadhaar_xml"]["is_xml"] is True
    finally:
        try:
            os.remove(p)
        except OSError:
            pass

