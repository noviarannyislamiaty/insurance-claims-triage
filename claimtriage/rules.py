"""Straight-through-processing (STP) eligibility, red-flag rules and queue routing.

Hard flags (or two+ soft flags) send a claim to the SIU review queue; a single soft
flag only blocks straight-through processing and is shown to the adjuster.
Red flags here are *triage* signals that send a claim to a human special-investigation
review queue. They are transparent rules, not a fraud score, and never deny a claim.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Tuple

from .schema import ClaimExtraction, ClaimSubmission, CompletenessResult, LossType, Queue


@dataclass(frozen=True)
class TriageConfig:
    stp_max_damage: float = 3000.0
    stp_min_confidence: float = 0.70
    stp_min_policy_days: int = 60
    stp_max_prior_claims: int = 1
    stp_loss_types: Tuple[LossType, ...] = (LossType.AUTO_GLASS, LossType.AUTO_COLLISION,
                                            LossType.HOME_WATER, LossType.HOME_STORM)
    senior_damage_threshold: float = 25000.0
    new_policy_days: int = 30
    late_report_days: int = 30
    near_sum_insured_ratio: float = 0.9
    many_prior_claims: int = 3
    siu_min_flags: int = 2  # two or more soft flags -> SIU review
    hard_flags: Tuple[str, ...] = ("incident_before_policy_start", "incident_date_in_future",
                                   "damage_near_sum_insured", "suspicious_wording")
    suspicious_patterns: Tuple[str, ...] = (r"cash receipts", r"lost all receipts", r"cash preferred",
                                            r"payment urgently")


DEFAULT_CONFIG = TriageConfig()


def red_flags(sub: ClaimSubmission, ext: ClaimExtraction, cfg: TriageConfig = DEFAULT_CONFIG) -> List[str]:
    flags: List[str] = []
    if ext.incident_date is not None:
        if ext.incident_date > sub.submitted_date:
            flags.append("incident_date_in_future")
        if ext.incident_date < sub.policy_start_date:
            flags.append("incident_before_policy_start")
        elif (ext.incident_date - sub.policy_start_date).days < cfg.new_policy_days:
            flags.append("loss_within_30_days_of_inception")
        if (sub.submitted_date - ext.incident_date).days > cfg.late_report_days:
            flags.append("late_reporting")
    if ext.loss_type in (LossType.AUTO_THEFT, LossType.HOME_THEFT) and ext.police_report is False:
        flags.append("theft_without_police_report")
    if ext.estimated_damage is not None and ext.estimated_damage >= cfg.near_sum_insured_ratio * sub.sum_insured:
        flags.append("damage_near_sum_insured")
    if sub.prior_claims_12m >= cfg.many_prior_claims:
        flags.append("frequent_prior_claims")
    low = sub.description.lower()
    if any(re.search(p, low) for p in cfg.suspicious_patterns):
        flags.append("suspicious_wording")
    return flags


def stp_eligibility(sub: ClaimSubmission, ext: ClaimExtraction, comp: CompletenessResult, severity: str,
                    confidence: float, flags: List[str], cfg: TriageConfig = DEFAULT_CONFIG) -> Tuple[bool, List[str]]:
    """Return (eligible, reasons). Reasons list every failed check, or a single 'all checks passed'."""
    fails: List[str] = []
    if not comp.complete:
        fails.append("incomplete: " + ",".join(comp.missing_fields))
    if ext.loss_type not in cfg.stp_loss_types:
        fails.append(f"loss type {ext.loss_type.value if ext.loss_type else 'unknown'} not STP-eligible")
    if severity != "low":
        fails.append(f"predicted severity {severity}")
    elif confidence < cfg.stp_min_confidence:
        fails.append(f"severity confidence {confidence:.2f} < {cfg.stp_min_confidence}")
    if ext.injuries:
        fails.append("injuries reported")
    if ext.estimated_damage is None or ext.estimated_damage > cfg.stp_max_damage:
        fails.append(f"damage not <= {cfg.stp_max_damage:.0f}")
    if ext.loss_type == LossType.AUTO_COLLISION and (ext.vehicles_involved or 0) > 1:
        fails.append("multi-vehicle collision")
    if ext.incident_date is not None and (ext.incident_date - sub.policy_start_date).days < cfg.stp_min_policy_days:
        fails.append("policy younger than 60 days at loss")
    if sub.prior_claims_12m > cfg.stp_max_prior_claims:
        fails.append("more than 1 prior claim in 12 months")
    if flags:
        fails.append("red flags present")
    return (not fails, fails or ["all checks passed"])


def route(ext: ClaimExtraction, severity: str, stp: bool, flags: List[str],
          cfg: TriageConfig = DEFAULT_CONFIG) -> Tuple[Queue, str]:
    hard = [f for f in flags if f in cfg.hard_flags]
    if hard or len(flags) >= cfg.siu_min_flags:
        return Queue.SIU_REVIEW, "red flags: " + ", ".join(flags)
    if stp:
        return Queue.FAST_TRACK, "straight-through eligible"
    if severity == "high":
        return Queue.SENIOR, "predicted high severity"
    if ext.injuries and (ext.injury_count or 0) >= 2:
        return Queue.SENIOR, "multiple injuries"
    if ext.loss_type == LossType.HOME_FIRE and ext.injuries:
        return Queue.SENIOR, "fire with injury"
    if ext.estimated_damage is not None and ext.estimated_damage > cfg.senior_damage_threshold:
        return Queue.SENIOR, f"damage above {cfg.senior_damage_threshold:.0f}"
    if flags:  # a single soft flag: human adjuster checks it, no SIU referral
        return Queue.STANDARD, "single soft flag for adjuster attention: " + flags[0]
    return Queue.STANDARD, "default adjuster handling"
