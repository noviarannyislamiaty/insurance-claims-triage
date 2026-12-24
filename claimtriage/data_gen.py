"""Seeded generator of synthetic FNOL submissions with gold labels.

Every claim, person and place is invented. Gold labels (``gold_*`` columns) record
what the text actually states, so extraction accuracy can be measured honestly:
if the text omits a fact, the gold value is empty (None).
"""
from __future__ import annotations

import json
import math
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

SERVICE_AREA_CITIES = [
    "Riverton", "Oakvale", "Westbrook", "Lakemont", "Pine Hollow", "Brightwater",
    "Calder Bay", "Fernmoor", "Stonebridge", "Marlow Heights", "Kestrel Point", "Ashford",
]
OUT_OF_AREA_CITIES = ["Glenhaven", "Dunmore", "Silverfield"]

AUTO_TYPES = ["auto_collision", "auto_theft", "auto_glass"]
HOME_TYPES = ["home_water", "home_fire", "home_theft", "home_storm"]
NUM_WORDS = {1: "one", 2: "two", 3: "three", 4: "four"}

DAMAGE_RANGES = {  # (low, high) of true damage in USD, log-uniform
    "auto_collision": (600, 45000),
    "auto_theft": (4000, 52000),
    "auto_glass": (150, 1800),
    "home_water": (500, 40000),
    "home_fire": (2500, 180000),
    "home_theft": (400, 25000),
    "home_storm": (500, 60000),
}

EVENT_SENTENCES = {
    "auto_collision": {
        1: ["I lost control on a wet road and hit a lamp post.", "My car slid into a guard rail.",
            "I reversed into a concrete pillar in a parking garage."],
        2: ["I was rear-ended by another car at a red light.", "Another driver ran a stop sign and collided with my car.",
            "A van side-swiped my vehicle while changing lanes."],
        3: ["It was a three-car pileup on the highway.", "I was caught in a chain collision involving three vehicles."],
        4: ["Four vehicles were involved in a multi-car crash at the junction."],
    },
    "auto_theft": ["My car was stolen from the street overnight.", "Someone broke into the driveway and drove off with my vehicle.",
                   "My vehicle was taken from the station car park."],
    "auto_glass": ["A stone hit the windshield on the motorway and it cracked.", "The rear window shattered after a branch fell on it.",
                   "My windscreen has a long crack from flying gravel."],
    "home_water": ["A pipe burst under the kitchen sink and flooded the floor.", "The water heater leaked into the basement.",
                   "Water came through the ceiling from a failed upstairs bathroom seal."],
    "home_fire": ["A fire started in the kitchen from the stove.", "An electrical fire broke out in the garage.",
                  "Smoke and fire damaged the living room after a candle tipped over."],
    "home_theft": ["Our house was burgled while we were away.", "Someone broke in through the back door and took electronics and jewellery.",
                   "Thieves forced the garage door and stole tools and a bike."],
    "home_storm": ["A storm tore shingles off the roof.", "Hail damaged the roof and skylights.",
                   "High winds knocked a tree onto the fence and porch."],
}

SEVERITY_CUES = {
    "low": ["The damage looks minor.", "Only cosmetic damage as far as I can tell.", "It is a small repair."],
    "medium": ["The damage is moderate.", "It will need a proper repair at a shop.", "Several parts need replacing."],
    "high": ["The damage is extensive.", "It looks like a total loss.", "Major structural damage, it is not safe to use."],
}

RED_FLAG_PHRASES = ["I only have cash receipts for most items.", "I lost all receipts and paperwork.",
                    "I need the payment urgently, cash preferred."]

# Informal rewrites seen in phone/app transcripts. Some are deliberately outside the
# rule-based extractor's vocabulary so extraction accuracy is not trivially 100%.
MESSY_SWAPS = [
    ("Nobody was injured.", "nobody got hurt thank god."),
    ("No one was hurt.", "everyone walked away fine."),
    ("A police report was filed, reference", "cops came and gave me report no."),
    ("I reported it to the police.", "i rang the cops about it."),
    ("The repair estimate is", "garage reckons it'll be"),
    ("I was rear-ended by another car at a red light.", "some guy smashed into the back of me at the lights."),
]
MESSY_GOLD_EFFECT: dict = {}

FIRST_NAMES = ["Avery", "Jordan", "Riley", "Morgan", "Casey", "Quinn", "Rowan", "Sage", "Emerson", "Hayden"]
LAST_NAMES = ["Larkspur", "Thornbury", "Wexley", "Ondine", "Pellham", "Brackwood", "Quillon", "Haverly"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]


def _fmt_date(rng: np.random.Generator, d: date, submitted: date) -> str:
    delta = (submitted - d).days
    style = rng.integers(0, 6)
    if style == 0 and delta == 1:
        return "yesterday"
    if style == 1 and delta in (2, 3):
        return f"{NUM_WORDS[delta]} days ago"
    if style == 2:
        return f"on {d.isoformat()}"
    if style == 3:
        return f"on {MONTHS[d.month - 1]} {d.day}, {d.year}"
    if style == 4:
        return f"on {d.day:02d}/{d.month:02d}/{d.year}"
    return f"on {d.day} {MONTHS[d.month - 1]} {d.year}"


def _fmt_money(rng: np.random.Generator, amount: float) -> str:
    style = rng.integers(0, 5)
    if style == 0:
        return f"${amount:,.0f}"
    if style == 1:
        return f"{amount:.0f} dollars"
    if style == 2 and amount % 100 == 0 and amount >= 1000:
        k = amount / 1000
        return f"${k:g}k"
    if style == 3:
        return f"{amount:,.0f} USD"
    return f"USD {amount:,.0f}"


def _round_amount(x: float) -> float:
    step = 50 if x < 5000 else 100
    return float(max(step, round(x / step) * step))


def _true_severity(rng: np.random.Generator, loss_type: str, damage: float, injury_count: int) -> str:
    score = math.log(damage) + 1.2 * injury_count + (0.8 if loss_type == "home_fire" else 0.0)
    score += rng.normal(0, 0.45)
    if score < math.log(3500):
        return "low"
    if score < math.log(22000):
        return "medium"
    return "high"


def generate_claims(n: int = 1200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: List[Dict] = []
    base = date(2026, 1, 5)
    for i in range(n):
        policy_type = "auto" if rng.random() < 0.55 else "home"
        loss_type = str(rng.choice(AUTO_TYPES if policy_type == "auto" else HOME_TYPES,
                                   p=[0.6, 0.15, 0.25] if policy_type == "auto" else [0.35, 0.15, 0.2, 0.3]))
        submitted = base + timedelta(days=int(rng.integers(0, 330)))
        flags: List[str] = []

        report_lag = int(rng.integers(0, 6))
        if rng.random() < 0.05:
            report_lag = int(rng.integers(35, 90))
            flags.append("late_report")
        incident = submitted - timedelta(days=report_lag)

        tenure = int(rng.integers(90, 2500))
        if rng.random() < 0.07:
            tenure = int(rng.integers(3, 28))
            flags.append("new_policy")
        policy_start = incident - timedelta(days=tenure)

        lo, hi = DAMAGE_RANGES[loss_type]
        true_damage = _round_amount(math.exp(rng.uniform(math.log(lo), math.log(hi))))

        vehicles: Optional[int] = None
        injury_count = 0
        if loss_type == "auto_collision":
            vehicles = int(rng.choice([1, 2, 3, 4], p=[0.35, 0.5, 0.11, 0.04]))
            p_inj = 0.12 + 0.12 * (vehicles - 1)
            if rng.random() < p_inj:
                injury_count = int(rng.choice([1, 2, 3], p=[0.7, 0.22, 0.08]))
        elif loss_type in ("auto_theft", "auto_glass"):
            vehicles = 1
        elif loss_type == "home_fire" and rng.random() < 0.15:
            injury_count = 1

        sum_insured = float(rng.choice([15000, 25000, 40000, 60000]) if policy_type == "auto"
                            else rng.choice([150000, 250000, 400000]))
        true_damage = min(true_damage, _round_amount(0.85 * sum_insured))
        if rng.random() < 0.03:
            true_damage = _round_amount(sum_insured * rng.uniform(0.92, 1.0))
            flags.append("damage_near_sum_insured")
        prior_claims = int(rng.choice([0, 1, 2, 3, 4], p=[0.66, 0.2, 0.09, 0.03, 0.02]))
        if prior_claims >= 3:
            flags.append("frequent_prior_claims")

        severity = _true_severity(rng, loss_type, true_damage, injury_count)

        # ---- compose free text; record only what the text states ----
        city = str(rng.choice(OUT_OF_AREA_CITIES)) if rng.random() < 0.06 else str(rng.choice(SERVICE_AREA_CITIES))
        parts: List[str] = []
        gold: Dict = {"loss_type": loss_type}

        if loss_type == "auto_collision":
            event = str(rng.choice(EVENT_SENTENCES[loss_type][vehicles]))
        else:
            event = str(rng.choice(EVENT_SENTENCES[loss_type]))

        if rng.random() < 0.92:
            date_txt = _fmt_date(rng, incident, submitted)
            gold["incident_date"] = incident.isoformat()
        else:
            date_txt, gold["incident_date"] = "", None
        if rng.random() < 0.9:
            loc_style = rng.integers(0, 3)
            loc_txt = (f"in {city}" if loc_style == 0 else
                       f"on Main Street in {city}" if loc_style == 1 else f"near the town centre of {city}")
            gold["location"] = city
        else:
            loc_txt, gold["location"] = "", None

        opener = " ".join(x for x in [f"This happened {date_txt}" if date_txt else "", loc_txt] if x)
        parts.append((opener + ". " if opener else "") + event)

        if rng.random() < 0.55:
            parts.append(str(rng.choice(SEVERITY_CUES[severity])))

        # vehicles
        gold["vehicles_involved"] = vehicles if loss_type == "auto_collision" else (1 if vehicles else None)

        # injuries
        inj_applicable = loss_type in ("auto_collision", "home_fire")
        if inj_applicable and rng.random() < 0.85:
            if injury_count == 0:
                parts.append(str(rng.choice(["Nobody was injured.", "No one was hurt.", "There were no injuries."])))
            elif injury_count == 1:
                parts.append(str(rng.choice(["My passenger has neck pain and saw a doctor.",
                                             "One person was taken to hospital.", "I suffered a broken wrist."])))
            else:
                parts.append(f"{NUM_WORDS[injury_count].capitalize()} people were injured and went to hospital.")
            gold["injuries"], gold["injury_count"] = injury_count > 0, injury_count
        else:
            gold["injuries"], gold["injury_count"] = None, None
            if inj_applicable and injury_count > 0:
                severity = severity  # injuries exist but were not mentioned; label still reflects them

        # police
        police_needed = loss_type in ("auto_theft", "home_theft", "auto_collision")
        p_report = 0.8 if loss_type in ("auto_theft", "home_theft") else 0.5
        if police_needed and rng.random() < 0.88:
            if rng.random() < p_report:
                num = f"PR-{rng.integers(100000, 999999)}"
                if rng.random() < 0.7:
                    parts.append(f"A police report was filed, reference {num}.")
                    gold["police_report_number"] = num
                else:
                    parts.append("I reported it to the police.")
                    gold["police_report_number"] = None
                gold["police_report"] = True
            else:
                parts.append(str(rng.choice(["No police were involved.", "The police did not attend.",
                                             "I did not file a police report."])))
                gold["police_report"], gold["police_report_number"] = False, None
                if loss_type in ("auto_theft", "home_theft"):
                    flags.append("theft_without_police")
        else:
            gold["police_report"], gold["police_report_number"] = None, None

        # damage estimate (with deductible distractor sometimes)
        if rng.random() < 0.85:
            if rng.random() < 0.2:
                parts.append(f"My deductible is {_fmt_money(rng, float(rng.choice([250, 500, 1000])))}.")
            money = _fmt_money(rng, true_damage)
            parts.append(str(rng.choice([f"The repair estimate is {money}.", f"The shop quoted {money} for repairs.",
                                         f"I estimate the damage at about {money}.", f"Total loss value is around {money}."])))
            gold["estimated_damage"] = true_damage
        else:
            gold["estimated_damage"] = None

        if rng.random() < 0.03:
            parts.append(str(rng.choice(RED_FLAG_PHRASES)))
            flags.append("suspicious_wording")

        description = " ".join(parts)
        if rng.random() < 0.15:  # informal / phone-transcribed style
            for a, b in MESSY_SWAPS:
                if a in description and rng.random() < 0.6:
                    description = description.replace(a, b)
                    for key, val in MESSY_GOLD_EFFECT.get(b, {}).items():
                        gold[key] = val
            description = description.lower()
        rows.append({
            "claim_id": f"CLM-{26000 + i}",
            "policy_number": f"HM-{policy_type[0].upper()}-{rng.integers(10000, 99999)}",
            "policy_type": policy_type,
            "policy_start_date": policy_start.isoformat(),
            "submitted_date": submitted.isoformat(),
            "sum_insured": sum_insured,
            "prior_claims_12m": prior_claims,
            "channel": str(rng.choice(["web", "phone", "agent", "app"])),
            "claimant": f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}",
            "description": description,
            "true_damage": true_damage,
            "true_injury_count": injury_count,
            "true_severity": severity,
            "injected_flags": ";".join(flags),
            **{f"gold_{k}": v for k, v in gold.items()},
        })
    return pd.DataFrame(rows)


def save_dataset(df: pd.DataFrame, data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(data_dir / "claims.csv", index=False)
    records = json.loads(df.to_json(orient="records"))
    (data_dir / "claims_sample.json").write_text(json.dumps(records[:25], indent=2))


if __name__ == "__main__":  # pragma: no cover
    out = Path(__file__).resolve().parent.parent / "data"
    save_dataset(generate_claims(), out)
    print(f"wrote {out}")
