"""Structured extraction from FNOL free text.

``ExtractionProvider`` is the LLM-style interface: text + form fields in, a validated
``ClaimExtraction`` out. ``RuleBasedExtractor`` is the deterministic offline provider
(regex + keyword rules + a gazetteer of the insurer's service area) and is what the
demo and tests use. ``AnthropicExtractor`` is an optional real-LLM adapter that is
NOT exercised by the tests (no API key / no network in this project).
"""
from __future__ import annotations

import json
import os
import re
from datetime import date, datetime, timedelta
from typing import Dict, Optional, Protocol

from .data_gen import SERVICE_AREA_CITIES
from .schema import ClaimExtraction, ClaimSubmission, LossType

MONTHS = {m.lower(): i + 1 for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August",
     "September", "October", "November", "December"])}
WORD_NUMS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "a": 1, "an": 1}


class ExtractionProvider(Protocol):
    name: str

    def extract(self, submission: ClaimSubmission) -> ClaimExtraction:  # pragma: no cover - protocol
        ...


# ---------------------------------------------------------------- loss type
LOSS_KEYWORDS: Dict[LossType, list] = {
    LossType.AUTO_THEFT: [r"\bstolen\b", r"drove off with", r"\btaken from\b", r"car was taken"],
    LossType.AUTO_GLASS: [r"windshield", r"windscreen", r"\bwindow shattered\b", r"rear window"],
    LossType.AUTO_COLLISION: [r"rear-ended", r"collid", r"collision", r"crash", r"pileup", r"hit a", r"slid into",
                              r"side-swiped", r"reversed into", r"guard rail", r"lamp post"],
    LossType.HOME_FIRE: [r"\bfire\b", r"smoke", r"burn"],
    LossType.HOME_WATER: [r"pipe burst", r"\bleak", r"flood", r"water heater", r"water came"],
    LossType.HOME_THEFT: [r"burgl", r"broke in", r"thieves", r"\bstole\b"],
    LossType.HOME_STORM: [r"storm", r"hail", r"high winds", r"shingles", r"tree onto"],
}
AUTO = {LossType.AUTO_THEFT, LossType.AUTO_GLASS, LossType.AUTO_COLLISION}


def extract_loss_type(text: str, policy_type: Optional[str] = None) -> Optional[LossType]:
    t = text.lower()
    scores: Dict[LossType, int] = {}
    for lt, pats in LOSS_KEYWORDS.items():
        if policy_type == "auto" and lt not in AUTO:
            continue
        if policy_type == "home" and lt in AUTO:
            continue
        s = sum(1 for p in pats if re.search(p, t))
        if s:
            scores[lt] = s
    if not scores:
        return None
    # glass/theft keywords are specific; prefer them over generic collision words
    priority = [LossType.AUTO_THEFT, LossType.AUTO_GLASS, LossType.HOME_FIRE, LossType.HOME_THEFT]
    best = max(scores.values())
    for lt in priority:
        if scores.get(lt) == best:
            return lt
    return max(scores, key=lambda k: scores[k])


# ---------------------------------------------------------------- dates
def extract_incident_date(text: str, reference: date) -> Optional[date]:
    t = text.lower()
    if re.search(r"\byesterday\b", t):
        return reference - timedelta(days=1)
    m = re.search(r"\b(one|two|three|four|five|six|\d+) days? ago\b", t)
    if m:
        n = WORD_NUMS.get(m.group(1)) or int(m.group(1))
        return reference - timedelta(days=n)
    m = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", t)
    if m:
        return _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = re.search(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", t)  # day/month/year (insurer locale)
    if m:
        return _safe_date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
    mon = "|".join(MONTHS)
    m = re.search(rf"\b({mon}) (\d{{1,2}}),? (\d{{4}})\b", t)
    if m:
        return _safe_date(int(m.group(3)), MONTHS[m.group(1)], int(m.group(2)))
    m = re.search(rf"\b(\d{{1,2}}) ({mon}),? (\d{{4}})\b", t)
    if m:
        return _safe_date(int(m.group(3)), MONTHS[m.group(2)], int(m.group(1)))
    return None


def _safe_date(y: int, mth: int, d: int) -> Optional[date]:
    try:
        return date(y, mth, d)
    except ValueError:
        return None


# ---------------------------------------------------------------- location
def extract_location(text: str) -> Optional[str]:
    for city in sorted(SERVICE_AREA_CITIES, key=len, reverse=True):
        if re.search(rf"\b{re.escape(city)}\b", text, re.IGNORECASE):
            return city
    # fallback: "in <Capitalised Place>" not followed by a month or common words
    for m in re.finditer(r"\b(?:in|of|near) ([A-Z][a-z]+(?: [A-Z][a-z]+)?)\b", text):
        cand = m.group(1)
        if cand.split()[0].lower() in MONTHS or cand in {"Main Street", "My", "The"}:
            continue
        return cand
    return None


# ---------------------------------------------------------------- injuries
NO_INJURY = [r"nobody was (injured|hurt)", r"no one was (injured|hurt)", r"no injur", r"not injured", r"unhurt"]
ONE_INJURY = [r"passenger has", r"one person was", r"i suffered", r"broken (wrist|arm|leg)", r"neck pain",
              r"taken to hospital", r"whiplash"]


def extract_injuries(text: str) -> tuple:
    t = text.lower()
    if any(re.search(p, t) for p in NO_INJURY):
        return False, 0
    m = re.search(r"\b(one|two|three|four|five|\d+) (?:people|persons|passengers) (?:were|was) (?:injured|hurt)", t)
    if m:
        n = WORD_NUMS.get(m.group(1)) or int(m.group(1))
        return True, n
    if any(re.search(p, t) for p in ONE_INJURY):
        return True, 1
    return None, None


# ---------------------------------------------------------------- police
def extract_police(text: str) -> tuple:
    t = text.lower()
    num = re.search(r"\b(PR-\d{6})\b", text, re.IGNORECASE)
    if re.search(r"no police|police did not|did not (file|make) a police|without a police", t):
        return False, None
    if num or re.search(r"police report (was )?filed|reported it to the police|called the police", t):
        return True, num.group(1).upper() if num else None
    return None, None


# ---------------------------------------------------------------- vehicles
def extract_vehicles(text: str, loss_type: Optional[LossType]) -> Optional[int]:
    if loss_type in (LossType.AUTO_THEFT, LossType.AUTO_GLASS):
        return 1
    if loss_type != LossType.AUTO_COLLISION:
        return None
    t = text.lower()
    m = re.search(r"\b(two|three|four|five|\d+)[- ](?:car|vehicle)", t) or \
        re.search(r"\b(two|three|four|five|\d+) vehicles\b", t) or \
        re.search(r"involving (two|three|four|five|\d+)", t)
    if m:
        return WORD_NUMS.get(m.group(1)) or int(m.group(1))
    if re.search(r"another (car|driver|vehicle)|a (van|truck|bus|car) ", t):
        return 2
    return 1


# ---------------------------------------------------------------- damage
MONEY = re.compile(
    r"(?:\$|USD\s?)\s?(\d[\d,]*(?:\.\d+)?)\s?(k)?\b|(\d[\d,]*(?:\.\d+)?)\s?(k)?\s?(?:dollars|USD)\b",
    re.IGNORECASE)
DAMAGE_CONTEXT = re.compile(r"estimate|quoted|damage|repair|loss value|cost", re.IGNORECASE)
EXCLUDE_CONTEXT = re.compile(r"deductible|excess|premium", re.IGNORECASE)


def _to_amount(num: str, k: Optional[str]) -> float:
    v = float(num.replace(",", ""))
    return v * 1000 if k else v


def extract_damage(text: str) -> Optional[float]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    fallback = None
    for s in sentences:
        if EXCLUDE_CONTEXT.search(s):
            continue
        for m in MONEY.finditer(s):
            amount = _to_amount(m.group(1) or m.group(3), m.group(2) or m.group(4))
            if DAMAGE_CONTEXT.search(s):
                return amount
            fallback = fallback if fallback is not None else amount
    return fallback


class RuleBasedExtractor:
    """Deterministic offline extractor; same contract as an LLM provider."""

    name = "rule_based"

    def extract(self, submission: ClaimSubmission) -> ClaimExtraction:
        text = submission.description
        lt = extract_loss_type(text, submission.policy_type)
        injuries, inj_count = extract_injuries(text)
        police, police_num = extract_police(text)
        return ClaimExtraction(
            loss_type=lt,
            incident_date=extract_incident_date(text, submission.submitted_date),
            location=extract_location(text),
            injuries=injuries,
            injury_count=inj_count,
            police_report=police,
            police_report_number=police_num,
            vehicles_involved=extract_vehicles(text, lt),
            estimated_damage=extract_damage(text),
        )


class AnthropicExtractor:  # pragma: no cover - requires network + API key; UNTESTED
    """Optional real-LLM adapter. Not exercised by tests. Needs ANTHROPIC_API_KEY and the
    `anthropic` package. Output is validated against the same Pydantic schema."""

    name = "anthropic"

    def __init__(self, model: Optional[str] = None):
        import anthropic  # lazy import

        self.client = anthropic.Anthropic()
        self.model = model or os.environ.get("CLAIMTRIAGE_MODEL", "claude-sonnet-4-5")

    def extract(self, submission: ClaimSubmission) -> ClaimExtraction:
        schema = json.dumps(ClaimExtraction.model_json_schema())
        prompt = (
            "Extract FNOL claim facts as JSON matching this schema. Use null when the text "
            f"does not state a fact. Relative dates are relative to {submission.submitted_date}.\n"
            f"Schema: {schema}\nPolicy type: {submission.policy_type}\nText: {submission.description}"
        )
        msg = self.client.messages.create(model=self.model, max_tokens=600,
                                          messages=[{"role": "user", "content": prompt}])
        raw = msg.content[0].text
        raw = raw[raw.find("{"): raw.rfind("}") + 1]
        return ClaimExtraction.model_validate_json(raw)


def get_provider(name: Optional[str] = None) -> ExtractionProvider:
    name = (name or os.environ.get("CLAIMTRIAGE_PROVIDER", "rule_based")).lower()
    if name == "rule_based":
        return RuleBasedExtractor()
    if name == "anthropic":  # pragma: no cover
        return AnthropicExtractor()
    raise ValueError(f"unknown extraction provider: {name}")
