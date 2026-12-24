"""End-to-end triage: extract -> completeness -> severity -> red flags -> STP -> route."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Iterable, List, Optional

import pandas as pd

from .completeness import check_completeness
from .extractor import ExtractionProvider, RuleBasedExtractor
from .rules import DEFAULT_CONFIG, TriageConfig, red_flags, route, stp_eligibility
from .schema import ClaimExtraction, ClaimSubmission, Severity, TriageDecision
from .severity import SeverityModel

SUBMISSION_COLUMNS = ["claim_id", "policy_number", "policy_type", "policy_start_date", "submitted_date",
                      "sum_insured", "prior_claims_12m", "channel", "description"]


def submissions_from_frame(df: pd.DataFrame) -> List[ClaimSubmission]:
    return [ClaimSubmission(**{c: r[c] for c in SUBMISSION_COLUMNS}) for r in df.to_dict("records")]


def gold_extractions_from_frame(df: pd.DataFrame) -> List[ClaimExtraction]:
    out = []
    for r in df.to_dict("records"):
        vals = {}
        for f in ClaimExtraction.model_fields:
            v = r.get(f"gold_{f}")
            if v is None or (isinstance(v, float) and pd.isna(v)):
                v = None
            vals[f] = v
        for f in ("injury_count", "vehicles_involved"):
            if vals[f] is not None:
                vals[f] = int(vals[f])
        if vals["injuries"] is not None:
            vals["injuries"] = bool(vals["injuries"])
        if vals["police_report"] is not None:
            vals["police_report"] = bool(vals["police_report"])
        out.append(ClaimExtraction(**vals))
    return out


class TriagePipeline:
    def __init__(self, model: SeverityModel, provider: Optional[ExtractionProvider] = None,
                 config: TriageConfig = DEFAULT_CONFIG):
        self.model = model
        self.provider = provider or RuleBasedExtractor()
        self.config = config

    @classmethod
    def train(cls, df: pd.DataFrame, provider: Optional[ExtractionProvider] = None,
              config: TriageConfig = DEFAULT_CONFIG) -> "TriagePipeline":
        provider = provider or RuleBasedExtractor()
        subs = submissions_from_frame(df)
        exts = [provider.extract(s) for s in subs]
        model = SeverityModel().fit(subs, exts, list(df["true_severity"]))
        return cls(model, provider, config)

    def decide(self, sub: ClaimSubmission, ext: ClaimExtraction, severity: str, conf: float) -> TriageDecision:
        comp = check_completeness(sub, ext)
        flags = red_flags(sub, ext, self.config)
        stp, reasons = stp_eligibility(sub, ext, comp, severity, conf, flags, self.config)
        queue, why = route(ext, severity, stp, flags, self.config)
        return TriageDecision(claim_id=sub.claim_id, extraction=ext, completeness=comp,
                              severity=Severity(severity), severity_confidence=round(conf, 4),
                              stp_eligible=stp, stp_reasons=reasons, red_flags=flags,
                              queue=queue, routing_reason=why)

    def triage(self, sub: ClaimSubmission) -> TriageDecision:
        return self.triage_many([sub])[0]

    def triage_many(self, subs: List[ClaimSubmission]) -> List[TriageDecision]:
        exts = [self.provider.extract(s) for s in subs]
        preds = self.model.predict_with_confidence(subs, exts)
        return [self.decide(s, e, p, c) for s, e, (p, c) in zip(subs, exts, preds)]
