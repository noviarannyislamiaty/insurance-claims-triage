import json

import pytest
from fastapi.testclient import TestClient

from claimtriage import api
from claimtriage.demo import run

PAYLOAD = {
    "claim_id": "CLM-API1", "policy_number": "HM-A-55555", "policy_type": "auto",
    "policy_start_date": "2024-02-01", "submitted_date": "2026-06-10", "sum_insured": 25000,
    "prior_claims_12m": 0, "channel": "app",
    "description": "This happened yesterday in Lakemont. A stone hit the windshield and it cracked. "
                   "The repair estimate is $300.",
}


@pytest.fixture(scope="module")
def client():
    return TestClient(api.app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["provider"] == "rule_based"


def test_triage_endpoint(client):
    r = client.post("/triage", json=PAYLOAD)
    assert r.status_code == 200
    body = r.json()
    assert body["claim_id"] == "CLM-API1"
    assert body["extraction"]["loss_type"] == "auto_glass"
    assert body["queue"] in {"fast_track", "standard_adjuster", "senior_adjuster", "special_investigation_review"}


def test_triage_validation_error(client):
    bad = dict(PAYLOAD, policy_type="boat")
    assert client.post("/triage", json=bad).status_code == 422
    assert client.post("/triage", json=dict(PAYLOAD, description="")).status_code == 422


def test_batch_endpoint_and_limits(client):
    r = client.post("/triage/batch", json=[PAYLOAD, dict(PAYLOAD, claim_id="CLM-API2")])
    assert r.status_code == 200 and [d["claim_id"] for d in r.json()] == ["CLM-API1", "CLM-API2"]
    assert client.post("/triage/batch", json=[]).status_code == 422
    assert client.post("/triage/batch", json=[PAYLOAD] * (api.MAX_BATCH + 1)).status_code == 413


def test_demo_end_to_end(tmp_path):
    m = run(n=500, seed=11, out_dir=tmp_path / "out", data_dir=tmp_path / "data")
    out = tmp_path / "out"
    for f in ["metrics.json", "test_decisions.csv", "queue_distribution.png", "confusion_matrix.png",
              "extraction_accuracy.png", "sample_info_requests.txt", "sample_decisions.json"]:
        assert (out / f).exists() and (out / f).stat().st_size > 0, f
    assert (out / "queue_distribution.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    saved = json.loads((out / "metrics.json").read_text())
    assert saved["n_test"] == 125
    assert 0 <= m["triage"]["stp_rate"] <= 1
    assert m["extraction_accuracy"]["macro_field_accuracy"] > 0.9
    assert m["severity"]["macro_f1"] > 0.6
    assert "not sent" in (out / "sample_info_requests.txt").read_text()
