import sys
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from claimtriage.data_gen import generate_claims  # noqa: E402
from claimtriage.pipeline import TriagePipeline  # noqa: E402
from claimtriage.schema import ClaimSubmission  # noqa: E402


@pytest.fixture(scope="session")
def claims_df():
    return generate_claims(n=400, seed=7)


@pytest.fixture(scope="session")
def pipeline(claims_df):
    return TriagePipeline.train(claims_df)


def make_sub(description: str, **kw) -> ClaimSubmission:
    base = dict(claim_id="CLM-T1", policy_number="HM-A-12345", policy_type="auto",
                policy_start_date=date(2024, 1, 1), submitted_date=date(2026, 6, 10),
                sum_insured=25000.0, prior_claims_12m=0, channel="web", description=description)
    base.update(kw)
    return ClaimSubmission(**base)


@pytest.fixture
def sub_factory():
    return make_sub
