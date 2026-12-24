from datetime import date

from claimtriage.completeness import check_completeness, required_fields
from claimtriage.rules import DEFAULT_CONFIG, red_flags, route, stp_eligibility
from claimtriage.schema import ClaimExtraction, CompletenessResult, LossType, Queue

FULL = dict(loss_type=LossType.AUTO_GLASS, incident_date=date(2026, 6, 8), location="Riverton",
            injuries=None, injury_count=None, police_report=None, vehicles_involved=1, estimated_damage=600.0)


def ext(**kw):
    d = dict(FULL)
    d.update(kw)
    return ClaimExtraction(**d)


def test_required_fields_by_type():
    assert "vehicles_involved" in required_fields(LossType.AUTO_COLLISION)
    assert "police_report" in required_fields(LossType.HOME_THEFT)
    assert "injuries" in required_fields(LossType.HOME_FIRE)
    assert required_fields(LossType.HOME_STORM) == ["loss_type", "incident_date", "location", "estimated_damage"]


def test_complete_claim_has_no_draft(sub_factory):
    c = check_completeness(sub_factory("x"), ext())
    assert c.complete and c.missing_fields == [] and c.info_request_draft is None


def test_missing_fields_draft(sub_factory):
    c = check_completeness(sub_factory("x"), ext(location=None, estimated_damage=None))
    assert not c.complete
    assert c.missing_fields == ["location", "estimated_damage"]
    assert "CLM-T1" in c.info_request_draft and "not sent" in c.info_request_draft
    assert "repair quote" in c.info_request_draft


def test_theft_needs_police_number(sub_factory):
    c = check_completeness(sub_factory("x"), ext(loss_type=LossType.AUTO_THEFT, police_report=True))
    assert "police_report_number" in c.missing_fields


def test_unknown_loss_type_is_incomplete(sub_factory):
    c = check_completeness(sub_factory("x"), ext(loss_type=None))
    assert "loss_type" in c.missing_fields


def test_no_flags_on_clean_claim(sub_factory):
    assert red_flags(sub_factory("clean claim"), ext()) == []


def test_new_policy_and_before_start(sub_factory):
    s = sub_factory("x", policy_start_date=date(2026, 6, 1))
    assert "loss_within_30_days_of_inception" in red_flags(s, ext(incident_date=date(2026, 6, 5)))
    assert "incident_before_policy_start" in red_flags(s, ext(incident_date=date(2026, 5, 20)))


def test_future_and_late(sub_factory):
    s = sub_factory("x")
    assert "incident_date_in_future" in red_flags(s, ext(incident_date=date(2026, 7, 1)))
    assert "late_reporting" in red_flags(s, ext(incident_date=date(2026, 4, 1)))


def test_theft_without_police_and_sum_insured(sub_factory):
    s = sub_factory("x", sum_insured=10000.0)
    f = red_flags(s, ext(loss_type=LossType.AUTO_THEFT, police_report=False, estimated_damage=9500.0))
    assert "theft_without_police_report" in f and "damage_near_sum_insured" in f


def test_prior_claims_and_wording(sub_factory):
    s = sub_factory("I lost all receipts and paperwork.", prior_claims_12m=4)
    f = red_flags(s, ext())
    assert "frequent_prior_claims" in f and "suspicious_wording" in f


def _ok_comp():
    return CompletenessResult(complete=True, missing_fields=[])


def test_stp_eligible_happy_path(sub_factory):
    ok, reasons = stp_eligibility(sub_factory("x"), ext(), _ok_comp(), "low", 0.9, [])
    assert ok and reasons == ["all checks passed"]


def test_stp_blockers(sub_factory):
    s = sub_factory("x", prior_claims_12m=2)
    ok, reasons = stp_eligibility(s, ext(estimated_damage=5000.0, injuries=True), _ok_comp(), "medium", 0.9, ["x"])
    assert not ok
    joined = " | ".join(reasons)
    for part in ["predicted severity medium", "injuries", "damage not", "prior claim", "red flags"]:
        assert part in joined


def test_stp_low_confidence_and_loss_type(sub_factory):
    ok, reasons = stp_eligibility(sub_factory("x"), ext(loss_type=LossType.HOME_FIRE), _ok_comp(), "low", 0.5, [])
    assert not ok
    assert any("confidence" in r for r in reasons) and any("not STP-eligible" in r for r in reasons)


def test_stp_multi_vehicle_and_young_policy(sub_factory):
    s = sub_factory("x", policy_start_date=date(2026, 5, 1))
    ok, reasons = stp_eligibility(s, ext(loss_type=LossType.AUTO_COLLISION, vehicles_involved=2), _ok_comp(), "low", 0.9, [])
    assert not ok and "multi-vehicle collision" in reasons and "policy younger than 60 days at loss" in reasons


def test_route_order():
    e = ext()
    assert route(e, "low", True, [])[0] == Queue.FAST_TRACK
    assert route(e, "low", True, ["suspicious_wording"])[0] == Queue.SIU_REVIEW
    assert route(e, "low", False, ["late_reporting", "frequent_prior_claims"])[0] == Queue.SIU_REVIEW
    q, why = route(e, "low", False, ["late_reporting"])
    assert q == Queue.STANDARD and "late_reporting" in why
    assert route(e, "high", False, [])[0] == Queue.SENIOR
    assert route(ext(injuries=True, injury_count=2), "medium", False, [])[0] == Queue.SENIOR
    assert route(ext(loss_type=LossType.HOME_FIRE, injuries=True, injury_count=1), "medium", False, [])[0] == Queue.SENIOR
    assert route(ext(estimated_damage=30000.0), "medium", False, [])[0] == Queue.SENIOR
    assert route(e, "medium", False, [])[0] == Queue.STANDARD


def test_config_threshold_changes_behaviour(sub_factory):
    from dataclasses import replace
    cfg = replace(DEFAULT_CONFIG, stp_max_damage=500.0)
    ok, _ = stp_eligibility(sub_factory("x"), ext(), _ok_comp(), "low", 0.9, [], cfg)
    assert not ok
