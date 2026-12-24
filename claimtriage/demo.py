"""One-command demo: generate data, train, triage the held-out set, write metrics + charts.

Run from the project folder:  python -m claimtriage.demo
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from . import charts
from .data_gen import generate_claims, save_dataset
from .evaluate import extraction_accuracy, flag_recall, severity_metrics, triage_summary
from .extractor import RuleBasedExtractor
from .pipeline import TriagePipeline, gold_extractions_from_frame, submissions_from_frame
from .rules import route
from .schema import EXTRACTION_FIELDS
from .severity import CLASSES

ROOT = Path(__file__).resolve().parent.parent


def run(n: int = 1200, seed: int = 42, out_dir: Path | None = None, data_dir: Path | None = None) -> dict:
    out_dir = out_dir or ROOT / "outputs"
    data_dir = data_dir or ROOT / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = generate_claims(n=n, seed=seed)
    save_dataset(df, data_dir)
    train_df, test_df = train_test_split(df, test_size=0.25, random_state=seed, stratify=df["true_severity"])

    provider = RuleBasedExtractor()
    all_subs = submissions_from_frame(df)
    preds = [provider.extract(s) for s in all_subs]
    ext_acc = extraction_accuracy(preds, gold_extractions_from_frame(df))

    pipe = TriagePipeline.train(train_df, provider)
    test_subs = submissions_from_frame(test_df)
    decisions = pipe.triage_many(test_subs)
    y_true = list(test_df["true_severity"])
    y_pred = [d.severity.value for d in decisions]
    sev = severity_metrics(y_true, y_pred, CLASSES)
    summary = triage_summary(decisions)
    flags = flag_recall(decisions, list(test_df["injected_flags"].fillna("")))

    # routing agreement vs the same rules fed gold facts + true severity (isolates model/extraction error)
    gold_test = gold_extractions_from_frame(test_df)
    agree = 0
    for d, g, sub, ys in zip(decisions, gold_test, test_subs, y_true):
        gd = pipe.decide(sub, g, ys, 1.0)
        agree += int(gd.queue == d.queue)
    routing_agreement = agree / len(decisions)

    metrics = {
        "n_claims_total": len(df), "n_train": len(train_df), "n_test": len(test_df), "seed": seed,
        "extraction_accuracy": ext_acc, "severity": sev, "triage": summary, "siu_flags": flags,
        "routing_agreement_vs_gold_inputs": routing_agreement,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.DataFrame([{
        "claim_id": d.claim_id, "queue": d.queue.value, "severity": d.severity.value,
        "severity_confidence": d.severity_confidence, "stp_eligible": d.stp_eligible,
        "red_flags": ";".join(d.red_flags), "missing_fields": ";".join(d.completeness.missing_fields),
        "routing_reason": d.routing_reason,
    } for d in decisions]).to_csv(out_dir / "test_decisions.csv", index=False)
    drafts = [d for d in decisions if d.completeness.info_request_draft][:3]
    (out_dir / "sample_info_requests.txt").write_text(
        "\n\n----------\n\n".join(d.completeness.info_request_draft for d in drafts))
    (out_dir / "sample_decisions.json").write_text(
        json.dumps([d.model_dump(mode="json") for d in decisions[:5]], indent=2))

    charts.queue_distribution(summary["queue_counts"], out_dir / "queue_distribution.png")
    charts.confusion(sev["confusion_matrix"], CLASSES, out_dir / "confusion_matrix.png",
                     f"Severity (test) macro-F1 = {sev['macro_f1']:.3f}")
    charts.field_accuracy(ext_acc, EXTRACTION_FIELDS, out_dir / "extraction_accuracy.png")
    return metrics


def main() -> None:  # pragma: no cover - thin CLI
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    m = run(a.n, a.seed)
    e, s, t = m["extraction_accuracy"], m["severity"], m["triage"]
    print(f"Claims: {m['n_claims_total']} (train {m['n_train']}, test {m['n_test']})")
    print(f"Extraction macro field accuracy: {e['macro_field_accuracy']:.3f}  all-fields-correct: {e['all_fields_correct_rate']:.3f}")
    for f in EXTRACTION_FIELDS:
        print(f"  {f:22s} {e[f]:.3f}")
    print(f"Severity macro-F1: {s['macro_f1']:.3f}  accuracy: {s['accuracy']:.3f}")
    print(f"Straight-through rate: {t['stp_rate']:.3f}  incomplete: {t['incomplete_rate']:.3f}")
    print(f"Queues: {t['queue_counts']}")
    print(f"SIU flags: {m['siu_flags']}")
    print(f"Routing agreement vs gold inputs: {m['routing_agreement_vs_gold_inputs']:.3f}")
    print("Outputs written to outputs/")


if __name__ == "__main__":  # pragma: no cover
    main()
