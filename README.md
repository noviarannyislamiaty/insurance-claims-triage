# FNOL Claims Triage Automation (auto & home insurance)

Fictional client: **Harborline Mutual (fictional)**, a small auto & home insurer. Every claim,
person, policy and town in this repo is synthetic.

## Client problem
First-notice-of-loss (FNOL) submissions arrive as a web/app/phone form plus a free-text
"what happened" box. Intake handlers re-read every story to pull out the facts, chase
missing details, guess how serious the claim is and pick a queue by hand. Simple claims
(a cracked windshield) wait as long as complex ones, and odd patterns are noticed late.

## Solution
A transparent triage pipeline that, for each submission:

1. **Extracts structured facts** from the free text into a Pydantic schema (loss type, incident
   date, location, injuries + count, police report + reference, vehicles involved, estimated
   damage) through an LLM-style `ExtractionProvider` interface. The default provider is a
   deterministic offline rule/regex/keyword extractor; an optional Anthropic adapter is included.
2. **Checks completeness** per loss type and **drafts** a missing-information request
   (it is never sent; it is marked as a draft for a handler).
3. **Predicts severity** (low / medium / high) with a scikit-learn classifier on TF-IDF of the
   description plus structured features (log damage, injuries, vehicles, damage/sum-insured, loss type ...).
4. Applies **straight-through-processing (STP) eligibility rules** with an explicit reason for every failed check.
5. Raises **red-flag triage rules** (loss within 30 days of inception, incident before policy start or in
   the future, late reporting, theft with no police report, damage near sum insured, frequent prior
   claims, suspicious wording). These are rules for routing to human review, not a fraud score.
6. **Routes** to `fast_track`, `standard_adjuster`, `senior_adjuster` or `special_investigation_review`.

## Architecture
```
 ClaimSubmission (form fields + free text)
        |
        v
 ExtractionProvider ----------------> ClaimExtraction (Pydantic)
  (RuleBasedExtractor | AnthropicExtractor*)        |
        |                                            |
        +--------------+-----------------+-----------+
                       |                 |           |
              completeness.py     severity.py    rules.py
              missing fields +    TF-IDF + struct  red flags
              draft request       -> LogReg        + STP checks
                       \                |           /
                        +----- rules.route() ------+
                                   |
                         TriageDecision (queue + reasons)
                                   |
                      FastAPI  POST /triage, /triage/batch
 * untested optional adapter
```

Code: `claimtriage/` (`schema.py`, `data_gen.py`, `extractor.py`, `completeness.py`, `features.py`,
`severity.py`, `rules.py`, `pipeline.py`, `evaluate.py`, `charts.py`, `api.py`, `demo.py`).

## How to run
```bash
python3 -m pip install -r requirements.txt
python run_demo.py            # or: python -m claimtriage.demo
uvicorn claimtriage.api:app   # then POST a claim to http://127.0.0.1:8000/triage
```
The demo regenerates the seeded dataset (`data/claims.csv`, 1,200 claims, seed 42), trains on 75%,
triages the 25% hold-out (300 claims) and writes `outputs/metrics.json`, `outputs/test_decisions.csv`,
`outputs/sample_decisions.json`, `outputs/sample_info_requests.txt` and three charts.

Example request body for `/triage`:
```json
{"claim_id": "CLM-1", "policy_number": "HM-A-55555", "policy_type": "auto",
 "policy_start_date": "2024-02-01", "submitted_date": "2026-06-10", "sum_insured": 25000,
 "prior_claims_12m": 0, "channel": "app",
 "description": "This happened yesterday in Lakemont. A stone hit the windshield and it cracked. The repair estimate is $300."}
```

## How to test
```bash
python -m pytest -q
```

## Measured results (from `python run_demo.py`, seed 42)
| Metric | Value |
|---|---|
| Extraction, macro field accuracy (9 fields, all 1,200 claims) | 0.995 |
| Extraction, claims with all 9 fields correct | 97.2% |
| Weakest fields: injuries / injury_count | 0.988 each |
| Severity macro-F1 (300 hold-out claims) | 0.894 (accuracy 0.893) |
| Straight-through (fast-track) rate | 14.3% (43 / 300) |
| Queues | standard 160, senior 68, fast-track 43, SIU review 29 |
| Claims needing more info (draft request created) | 38.0% (114) |
| Injected anomalies that raised at least one red flag | 94.1% (64 / 68) |
| SIU-review claims that had an injected anomaly | 100% (29 / 29) |
| Routing agreement vs. the same rules fed gold facts + true severity | 95.0% |

Charts: `outputs/queue_distribution.png`, `outputs/confusion_matrix.png`, `outputs/extraction_accuracy.png`.

Reading these numbers honestly: the free text is produced by a template generator with a 15%
"informal transcript" variant. The rule extractor was written against the same vocabulary, so the
~99% extraction accuracy is an upper bound for this synthetic data, not a forecast for real
customer text. The remaining errors come from informal phrasing that falls outside the rules
("nobody got hurt thank god", "i rang the cops about it"), which is exactly where an LLM provider
would be swapped in. Severity labels come from a noisy latent score of damage, injuries and loss type.

## What is tested / what is not
Tested (75 pytest tests, offline):
- each extractor function (loss type, five date formats + relative dates, location gazetteer and fallback,
  injuries, police reference, vehicle count, five money formats, deductible distractor);
- completeness rules and the drafted request text; every red-flag rule; every STP blocker; routing order;
- severity model: fit/predict, save/load round-trip, unfitted error, beats majority baseline on a new seed;
- pipeline invariants (fast-track implies STP, no flags, low severity, complete);
- FastAPI `/health`, `/triage`, `/triage/batch` incl. validation (422) and batch size limit (413);
- the full demo end to end, including PNG outputs.

Not tested / limitations:
- `AnthropicExtractor` (real LLM adapter) is **untested**: no API key or network was used. Select it with
  `CLAIMTRIAGE_PROVIDER=anthropic` and `ANTHROPIC_API_KEY`; it validates output against the same schema.
- No real claims data; thresholds (STP max damage 3,000, 30-day windows, etc.) are illustrative and
  would need tuning with the insurer's claims team.
- Missing-info requests are drafts only; nothing is sent. Red flags only route to human review.
- No authentication, persistence or audit logging on the API; it is a demo service.
