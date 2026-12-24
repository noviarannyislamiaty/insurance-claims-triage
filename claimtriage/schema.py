"""Pydantic schemas for FNOL submissions, extracted facts and triage decisions."""
from __future__ import annotations

from datetime import date
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


class LossType(str, Enum):
    AUTO_COLLISION = "auto_collision"
    AUTO_THEFT = "auto_theft"
    AUTO_GLASS = "auto_glass"
    HOME_WATER = "home_water"
    HOME_FIRE = "home_fire"
    HOME_THEFT = "home_theft"
    HOME_STORM = "home_storm"


AUTO_LOSSES = {LossType.AUTO_COLLISION, LossType.AUTO_THEFT, LossType.AUTO_GLASS}
HOME_LOSSES = {LossType.HOME_WATER, LossType.HOME_FIRE, LossType.HOME_THEFT, LossType.HOME_STORM}


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Queue(str, Enum):
    FAST_TRACK = "fast_track"
    STANDARD = "standard_adjuster"
    SENIOR = "senior_adjuster"
    SIU_REVIEW = "special_investigation_review"


class ClaimSubmission(BaseModel):
    """What arrives at first notice of loss: structured form fields plus free text."""

    claim_id: str
    policy_number: str
    policy_type: str = Field(pattern="^(auto|home)$")
    policy_start_date: date
    submitted_date: date
    sum_insured: float = Field(gt=0)
    prior_claims_12m: int = Field(ge=0, default=0)
    channel: str = "web"
    description: str = Field(min_length=1)


class ClaimExtraction(BaseModel):
    """Facts extracted from the free-text description (LLM-style structured output)."""

    loss_type: Optional[LossType] = None
    incident_date: Optional[date] = None
    location: Optional[str] = None
    injuries: Optional[bool] = None
    injury_count: Optional[int] = Field(default=None, ge=0)
    police_report: Optional[bool] = None
    police_report_number: Optional[str] = None
    vehicles_involved: Optional[int] = Field(default=None, ge=0)
    estimated_damage: Optional[float] = Field(default=None, ge=0)


class CompletenessResult(BaseModel):
    complete: bool
    missing_fields: List[str]
    info_request_draft: Optional[str] = None  # drafted only, never sent


class TriageDecision(BaseModel):
    claim_id: str
    extraction: ClaimExtraction
    completeness: CompletenessResult
    severity: Severity
    severity_confidence: float
    stp_eligible: bool
    stp_reasons: List[str]
    red_flags: List[str]
    queue: Queue
    routing_reason: str


EXTRACTION_FIELDS = [
    "loss_type",
    "incident_date",
    "location",
    "injuries",
    "injury_count",
    "police_report",
    "police_report_number",
    "vehicles_involved",
    "estimated_damage",
]
