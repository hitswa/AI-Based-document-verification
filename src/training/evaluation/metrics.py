"""
Evaluation metrics helpers.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def classification_metrics(y_true: List[int], y_pred: List[int], labels: Optional[List[int]] = None) -> Dict[str, Any]:
    acc = float(accuracy_score(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    return {"accuracy": acc, "confusion_matrix": cm, "report": report}

