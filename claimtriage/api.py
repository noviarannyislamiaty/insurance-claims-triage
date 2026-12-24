"""FastAPI service.  Run:  uvicorn claimtriage.api:app --reload

The severity model is trained at first use from the bundled data/claims.csv
(regenerated with the seeded generator if the file is missing).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

import pandas as pd
from fastapi import FastAPI, HTTPException

from .data_gen import generate_claims
from .pipeline import TriagePipeline
from .schema import ClaimSubmission, TriageDecision

DATA = Path(__file__).resolve().parent.parent / "data" / "claims.csv"
MAX_BATCH = 200

app = FastAPI(title="FNOL Claims Triage (fictional insurer)", version="1.0.0")


@lru_cache(maxsize=1)
def get_pipeline() -> TriagePipeline:
    df = pd.read_csv(DATA) if DATA.exists() else generate_claims()
    return TriagePipeline.train(df)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "provider": get_pipeline().provider.name}


@app.post("/triage", response_model=TriageDecision)
def triage(sub: ClaimSubmission) -> TriageDecision:
    return get_pipeline().triage(sub)


@app.post("/triage/batch", response_model=List[TriageDecision])
def triage_batch(subs: List[ClaimSubmission]) -> List[TriageDecision]:
    if not subs:
        raise HTTPException(status_code=422, detail="empty batch")
    if len(subs) > MAX_BATCH:
        raise HTTPException(status_code=413, detail=f"batch larger than {MAX_BATCH}")
    return get_pipeline().triage_many(subs)
