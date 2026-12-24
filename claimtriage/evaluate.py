"""Metrics: extraction field accuracy, severity macro-F1, STP rate, queue mix."""
from __future__ import annotations

from collections import Counter
from datetime import date
from typing import Dict, List

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from .schema import EXTRACTION_FIELDS, ClaimExtraction, TriageDecision


def field_equal(pred, gold) -> bool:
    if pred is None or gold is None:
        return pred is None and gold is None
    if hasattr(pred, "value"):
        pred = pred.value
    if hasattr(gold, "value"):
        gold = gold.value
    if isinstance(pred, date) or isinstance(gold, date):
        return str(pred) == str(gold)
    if isinstance(pred, bool) or isinstance(gold, bool):
        return bool(pred) == bool(gold)
    if isinstance(pred, (int, float)) and isinstance(gold, (int, float)):
        return abs(float(pred) - float(gold)) < 0.5
    return str(pred).strip().lower() == str(gold).strip().lower()


def extraction_accuracy(preds: List[ClaimExtraction], golds: List[ClaimExtraction]) -> Dict[str, float]:
    if len(preds) != len(golds) or not preds:
        raise ValueError("need equal, non-empty prediction and gold lists")
    out: Dict[str, float] = {}
    all_ok = np.ones(len(preds), dtype=bool)
    for f in EXTRACTION_FIELDS:
        ok = np.array([field_equal(getattr(p, f), getattr(g, f)) for p, g in zip(preds, golds)])
        out[f] = float(ok.mean())
        all_ok &= ok
    out["macro_field_accuracy"] = float(np.mean([out[f] for f in EXTRACTION_FIELDS]))
    out["all_fields_correct_rate"] = float(all_ok.mean())
    return out


def severity_metrics(y_true: List[str], y_pred: List[str], labels: List[str]) -> Dict:
    return {
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro")),
        "accuracy": float(np.mean(np.array(y_true) == np.array(y_pred))),
        "labels": labels,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def triage_summary(decisions: List[TriageDecision]) -> Dict:
    n = len(decisions)
    q = Counter(d.queue.value for d in decisions)
    flags = Counter(f for d in decisions for f in d.red_flags)
    return {
        "n_claims": n,
        "stp_rate": sum(d.stp_eligible for d in decisions) / n if n else 0.0,
        "incomplete_rate": sum(not d.completeness.complete for d in decisions) / n if n else 0.0,
        "info_requests_drafted": sum(d.completeness.info_request_draft is not None for d in decisions),
        "queue_counts": dict(q),
        "queue_share": {k: v / n for k, v in q.items()},
        "red_flag_counts": dict(flags),
    }


def flag_recall(decisions: List[TriageDecision], injected: List[str]) -> Dict[str, float]:
    """How rule flags line up with the anomalies injected by the generator.

    flag_recall: share of injected-anomaly claims that raised at least one red flag.
    siu_*: share of injected claims routed to SIU, and share of SIU claims that had an injection.
    """
    has = np.array([bool(x) for x in injected])
    siu = np.array([d.queue.value == "special_investigation_review" for d in decisions])
    flagged = np.array([bool(d.red_flags) for d in decisions])
    frec = float(flagged[has].mean()) if has.any() else float("nan")
    rec = float(siu[has].mean()) if has.any() else float("nan")
    prec = float(has[siu].mean()) if siu.any() else float("nan")
    return {"flag_recall_on_injected": frec, "siu_recall_on_injected": rec, "siu_precision_vs_injected": prec,
            "n_injected": int(has.sum()), "n_siu": int(siu.sum())}
