import json
from datetime import date

import numpy as np
import pytest
from pydantic import ValidationError

from claimtriage.data_gen import generate_claims, save_dataset
from claimtriage.evaluate import extraction_accuracy, field_equal, severity_metrics, triage_summary
from claimtriage.features import STRUCT_COLUMNS, structured_row
from claimtriage.pipeline import TriagePipeline, gold_extractions_from_frame, submissions_from_frame
from claimtriage.schema import ClaimExtraction, ClaimSubmission, Queue, TriageDecision
from claimtriage.severity import CLASSES, SeverityModel


def test_generator_seeded_and_shapes():
    a, b = generate_claims(50, seed=3), generate_claims(50, seed=3)
    assert a.equals(b)
    assert not a.equals(generate_claims(50, seed=4))
    assert set(a["true_severity"]) <= set(CLASSES)
    assert a["claim_id"].is_unique


def test_generator_gold_matches_text(claims_df):
    for r in claims_df.head(100).to_dict("records"):
        if isinstance(r["gold_location"], str):
            assert r["gold_location"].lower() in r["description"].lower()
        if isinstance(r["gold_police_report_number"], str):
            assert r["gold_police_report_number"].lower() in r["description"].lower()


def test_save_dataset(tmp_path, claims_df):
    save_dataset(claims_df.head(30), tmp_path)
    assert (tmp_path / "claims.csv").exists()
    assert len(json.loads((tmp_path / "claims_sample.json").read_text())) == 25


def test_bundled_dataset_present():
    from pathlib import Path
    import pandas as pd
    p = Path(__file__).resolve().parent.parent / "data" / "claims.csv"
    df = pd.read_csv(p)
    assert len(df) == 1200 and "description" in df.columns


def test_submission_validation():
    with pytest.raises(ValidationError):
        ClaimSubmission(claim_id="x", policy_number="p", policy_type="boat", policy_start_date=date(2025, 1, 1),
                        submitted_date=date(2026, 1, 1), sum_insured=1000, description="hi")
    with pytest.raises(ValidationError):
        ClaimSubmission(claim_id="x", policy_number="p", policy_type="auto", policy_start_date=date(2025, 1, 1),
                        submitted_date=date(2026, 1, 1), sum_insured=-5, description="hi")


def test_structured_row_handles_missing(sub_factory):
    row = structured_row(sub_factory("x"), ClaimExtraction())
    assert len(row) == len(STRUCT_COLUMNS)
    assert row[STRUCT_COLUMNS.index("damage_missing")] == 1.0
    assert all(np.isfinite(row))


def test_field_equal():
    assert field_equal(None, None) and not field_equal(None, 1)
    assert field_equal(date(2026, 1, 2), "2026-01-02")
    assert field_equal(4200.0, 4200) and not field_equal(4200.0, 4300)
    assert field_equal("Riverton", "riverton ")
    assert field_equal(True, 1.0)


def test_extraction_accuracy_perfect_and_errors():
    g = [ClaimExtraction(location="A"), ClaimExtraction(location="B")]
    assert extraction_accuracy(g, g)["all_fields_correct_rate"] == 1.0
    acc = extraction_accuracy([ClaimExtraction(location="A"), ClaimExtraction()], g)
    assert acc["location"] == 0.5
    with pytest.raises(ValueError):
        extraction_accuracy([], [])


def test_severity_metrics_shape():
    m = severity_metrics(["low", "high", "medium"], ["low", "high", "high"], CLASSES)
    assert np.array(m["confusion_matrix"]).sum() == 3 and 0 < m["macro_f1"] < 1


def test_unfitted_model_raises(sub_factory):
    with pytest.raises(RuntimeError):
        SeverityModel().predict([sub_factory("x")], [ClaimExtraction()])


def test_model_save_load_roundtrip(tmp_path, pipeline, claims_df):
    subs = submissions_from_frame(claims_df.head(20))
    exts = [pipeline.provider.extract(s) for s in subs]
    path = tmp_path / "m.pkl"
    pipeline.model.save(path)
    assert SeverityModel.load(path).predict(subs, exts) == pipeline.model.predict(subs, exts)


def test_model_beats_majority_on_holdout(claims_df, pipeline):
    test = generate_claims(300, seed=99)
    decs = pipeline.triage_many(submissions_from_frame(test))
    m = severity_metrics(list(test["true_severity"]), [d.severity.value for d in decs], CLASSES)
    majority = test["true_severity"].value_counts(normalize=True).max()
    assert m["accuracy"] > majority + 0.2
    assert m["macro_f1"] > 0.7


def test_confidence_in_range(pipeline, claims_df):
    decs = pipeline.triage_many(submissions_from_frame(claims_df.head(40)))
    assert all(0.0 < d.severity_confidence <= 1.0 for d in decs)


def test_triage_decision_consistency(pipeline, claims_df):
    decs = pipeline.triage_many(submissions_from_frame(claims_df))
    for d in decs:
        assert isinstance(d, TriageDecision)
        if d.queue == Queue.FAST_TRACK:
            assert d.stp_eligible and not d.red_flags and d.severity.value == "low"
            assert d.completeness.complete and not d.extraction.injuries
        if d.stp_eligible:
            assert d.queue == Queue.FAST_TRACK
        if not d.completeness.complete:
            assert d.completeness.info_request_draft
    summ = triage_summary(decs)
    assert sum(summ["queue_counts"].values()) == len(decs)
    assert abs(sum(summ["queue_share"].values()) - 1.0) < 1e-9


def test_glass_claim_fast_tracks(pipeline, sub_factory):
    s = sub_factory("This happened yesterday in Riverton. A stone hit the windshield on the motorway and it cracked. "
                    "Only cosmetic damage as far as I can tell. The repair estimate is $350.")
    d = pipeline.triage(s)
    assert d.severity.value == "low"
    assert d.queue == Queue.FAST_TRACK, d.stp_reasons


def test_serious_collision_goes_senior(pipeline, sub_factory):
    s = sub_factory("This happened yesterday in Oakvale. It was a three-car pileup on the highway. "
                    "It looks like a total loss. Two people were injured and went to hospital. "
                    "A police report was filed, reference PR-222333. The repair estimate is $21,000.")
    d = pipeline.triage(s)
    assert d.queue == Queue.SENIOR


def test_theft_without_police_on_new_policy_goes_siu(pipeline, sub_factory):
    s = sub_factory("This happened yesterday in Fernmoor. My car was stolen from the street overnight. "
                    "I did not file a police report. The repair estimate is $14,000.",
                    policy_start_date=date(2026, 5, 25))
    d = pipeline.triage(s)
    assert d.queue == Queue.SIU_REVIEW
    assert "theft_without_police_report" in d.red_flags


def test_vague_claim_gets_info_request(pipeline, sub_factory):
    d = pipeline.triage(sub_factory("Something happened to my car, please call me."))
    assert not d.completeness.complete and d.completeness.info_request_draft
    assert not d.stp_eligible


def test_gold_extractions_parse(claims_df):
    g = gold_extractions_from_frame(claims_df.head(50))
    assert len(g) == 50 and all(isinstance(x, ClaimExtraction) for x in g)
