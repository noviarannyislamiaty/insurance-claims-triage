"""Feature building for the severity classifier: TF-IDF text + structured features."""
from __future__ import annotations

import math
from typing import Iterable, List

import numpy as np
import pandas as pd

from .schema import ClaimExtraction, ClaimSubmission, LossType

LOSS_ORDER = [lt.value for lt in LossType]
STRUCT_COLUMNS = (
    ["log_damage", "damage_missing", "injury_count", "injuries_unknown", "vehicles",
     "police_yes", "log_sum_insured", "damage_ratio", "prior_claims"]
    + [f"lt_{x}" for x in LOSS_ORDER]
)


def structured_row(sub: ClaimSubmission, ext: ClaimExtraction) -> List[float]:
    dmg = ext.estimated_damage
    row = [
        math.log1p(dmg) if dmg is not None else 0.0,
        1.0 if dmg is None else 0.0,
        float(ext.injury_count or 0),
        1.0 if ext.injuries is None else 0.0,
        float(ext.vehicles_involved or 0),
        1.0 if ext.police_report else 0.0,
        math.log1p(sub.sum_insured),
        min((dmg or 0.0) / sub.sum_insured, 2.0),
        float(sub.prior_claims_12m),
    ]
    lt = ext.loss_type.value if ext.loss_type else None
    row += [1.0 if lt == x else 0.0 for x in LOSS_ORDER]
    return row


def structured_frame(pairs: Iterable) -> pd.DataFrame:
    return pd.DataFrame([structured_row(s, e) for s, e in pairs], columns=STRUCT_COLUMNS)


def model_input(subs: List[ClaimSubmission], exts: List[ClaimExtraction]) -> pd.DataFrame:
    df = structured_frame(zip(subs, exts))
    df.insert(0, "text", [s.description for s in subs])
    return df
