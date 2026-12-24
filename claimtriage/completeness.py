"""Completeness check and a drafted (never sent) missing-information request."""
from __future__ import annotations

from typing import List

from .schema import ClaimExtraction, ClaimSubmission, CompletenessResult, LossType

FIELD_QUESTIONS = {
    "loss_type": "What happened? Please describe the type of loss (for example collision, theft, water or storm damage).",
    "incident_date": "On what date did the incident happen?",
    "location": "Where did the incident happen (town or city)?",
    "injuries": "Was anyone injured? If so, how many people?",
    "police_report": "Was the incident reported to the police? If yes, please share the report reference.",
    "police_report_number": "Please share the police report reference number.",
    "vehicles_involved": "How many vehicles were involved?",
    "estimated_damage": "Do you have a repair quote or an estimate of the damage amount?",
}


def required_fields(loss_type: LossType | None) -> List[str]:
    req = ["loss_type", "incident_date", "location", "estimated_damage"]
    if loss_type == LossType.AUTO_COLLISION:
        req += ["injuries", "vehicles_involved", "police_report"]
    elif loss_type in (LossType.AUTO_THEFT, LossType.HOME_THEFT):
        req += ["police_report"]
    elif loss_type == LossType.HOME_FIRE:
        req += ["injuries"]
    return req


def check_completeness(sub: ClaimSubmission, ext: ClaimExtraction) -> CompletenessResult:
    missing = [f for f in required_fields(ext.loss_type) if getattr(ext, f) is None]
    if (ext.loss_type in (LossType.AUTO_THEFT, LossType.HOME_THEFT) and ext.police_report
            and not ext.police_report_number):
        missing.append("police_report_number")
    if not missing:
        return CompletenessResult(complete=True, missing_fields=[])
    lines = [f"{i}. {FIELD_QUESTIONS[f]}" for i, f in enumerate(missing, 1)]
    draft = (
        f"Subject: Claim {sub.claim_id} - a few details needed\n\n"
        "Hello,\n\nThank you for reporting your claim. To keep it moving, could you reply with:\n"
        + "\n".join(lines)
        + "\n\nKind regards,\nClaims Intake Team (DRAFT - not sent; requires handler review)"
    )
    return CompletenessResult(complete=False, missing_fields=missing, info_request_draft=draft)
