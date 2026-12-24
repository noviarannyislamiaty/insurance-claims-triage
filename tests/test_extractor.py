from datetime import date

import pytest

from claimtriage.extractor import (RuleBasedExtractor, extract_damage, extract_incident_date, extract_injuries,
                                   extract_location, extract_loss_type, extract_police, extract_vehicles,
                                   get_provider)
from claimtriage.schema import ClaimExtraction, LossType

REF = date(2026, 6, 10)


@pytest.mark.parametrize("text,ptype,expected", [
    ("I was rear-ended by another car at a red light.", "auto", LossType.AUTO_COLLISION),
    ("My car was stolen from the street overnight.", "auto", LossType.AUTO_THEFT),
    ("A stone hit the windshield and it cracked.", "auto", LossType.AUTO_GLASS),
    ("A pipe burst under the kitchen sink.", "home", LossType.HOME_WATER),
    ("An electrical fire broke out in the garage.", "home", LossType.HOME_FIRE),
    ("Our house was burgled while we were away.", "home", LossType.HOME_THEFT),
    ("Hail damaged the roof and skylights.", "home", LossType.HOME_STORM),
    ("I was caught in a chain collision involving three vehicles.", "auto", LossType.AUTO_COLLISION),
])
def test_loss_type(text, ptype, expected):
    assert extract_loss_type(text, ptype) == expected


def test_loss_type_respects_policy_type():
    # 'broke in' is a home-theft cue but must not be chosen on an auto policy
    assert extract_loss_type("Someone broke into the driveway and drove off with my vehicle.", "auto") == LossType.AUTO_THEFT


def test_loss_type_unknown():
    assert extract_loss_type("Please call me back.", "home") is None


@pytest.mark.parametrize("text,expected", [
    ("It happened yesterday.", date(2026, 6, 9)),
    ("It happened two days ago.", date(2026, 6, 8)),
    ("on 2026-03-14 in town", date(2026, 3, 14)),
    ("on 14/03/2026 in town", date(2026, 3, 14)),
    ("on March 4, 2026", date(2026, 3, 4)),
    ("on 4 March 2026", date(2026, 3, 4)),
])
def test_dates(text, expected):
    assert extract_incident_date(text, REF) == expected


def test_invalid_date_returns_none():
    assert extract_incident_date("on 31/02/2026", REF) is None
    assert extract_incident_date("no date here", REF) is None


def test_location_gazetteer_and_case():
    assert extract_location("This happened on Main Street in Marlow Heights.") == "Marlow Heights"
    assert extract_location("this happened in riverton.") == "Riverton"


def test_location_fallback_out_of_area_and_month_skip():
    assert extract_location("This happened on 2 May 2026 in Glenhaven.") == "Glenhaven"
    assert extract_location("It was in March, not sure where.") is None


@pytest.mark.parametrize("text,expected", [
    ("Nobody was injured.", (False, 0)),
    ("There were no injuries.", (False, 0)),
    ("My passenger has neck pain.", (True, 1)),
    ("Three people were injured and went to hospital.", (True, 3)),
    ("The car is damaged.", (None, None)),
])
def test_injuries(text, expected):
    assert extract_injuries(text) == expected


def test_police():
    assert extract_police("A police report was filed, reference PR-123456.") == (True, "PR-123456")
    assert extract_police("cops came and gave me report no. pr-654321.") == (True, "PR-654321")
    assert extract_police("No police were involved.") == (False, None)
    assert extract_police("I reported it to the police.") == (True, None)
    assert extract_police("Nothing else.") == (None, None)


def test_vehicles():
    assert extract_vehicles("It was a three-car pileup.", LossType.AUTO_COLLISION) == 3
    assert extract_vehicles("Another driver ran a stop sign.", LossType.AUTO_COLLISION) == 2
    assert extract_vehicles("I hit a lamp post.", LossType.AUTO_COLLISION) == 1
    assert extract_vehicles("Windshield cracked.", LossType.AUTO_GLASS) == 1
    assert extract_vehicles("Pipe burst.", LossType.HOME_WATER) is None


@pytest.mark.parametrize("text,expected", [
    ("The repair estimate is $4,200.", 4200.0),
    ("The shop quoted 950 dollars for repairs.", 950.0),
    ("I estimate the damage at about $4.2k.", 4200.0),
    ("Total loss value is around 12,300 USD.", 12300.0),
    ("The repair estimate is USD 7,800.", 7800.0),
])
def test_damage_formats(text, expected):
    assert extract_damage(text) == expected


def test_damage_ignores_deductible():
    assert extract_damage("My deductible is $500. The repair estimate is $3,100.") == 3100.0
    assert extract_damage("My deductible is $500.") is None


def test_rule_extractor_full(sub_factory):
    s = sub_factory("This happened yesterday in Oakvale. I was rear-ended by another car at a red light. "
                    "No one was hurt. A police report was filed, reference PR-111222. The repair estimate is $2,450.")
    e = RuleBasedExtractor().extract(s)
    assert isinstance(e, ClaimExtraction)
    assert e.loss_type == LossType.AUTO_COLLISION and e.incident_date == date(2026, 6, 9)
    assert e.location == "Oakvale" and e.injuries is False and e.vehicles_involved == 2
    assert e.police_report_number == "PR-111222" and e.estimated_damage == 2450.0


def test_get_provider_default_and_unknown():
    assert get_provider().name == "rule_based"
    with pytest.raises(ValueError):
        get_provider("nope")


def test_extractor_is_deterministic(claims_df, sub_factory):
    from claimtriage.pipeline import submissions_from_frame
    subs = submissions_from_frame(claims_df.head(30))
    r = RuleBasedExtractor()
    assert [r.extract(s) for s in subs] == [r.extract(s) for s in subs]
