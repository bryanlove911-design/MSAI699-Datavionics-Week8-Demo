"""Compare recorded predictions with technician-reviewed categories (shadow or pilot evaluation).

Reads records/predictions.jsonl and records/feedback.jsonl (written by the service; no narrative text).
The latest feedback for each (request_id, index) is used, so repeated submissions do not double-count.
Only predictions with a reviewed reference are scored; unreviewed predictions are reported, not assumed correct.

Usage: python training/shadow_report.py --records records --out results/shadow_report.json
"""
from __future__ import annotations
import argparse, json
from collections import Counter, defaultdict
from pathlib import Path


def read(path: Path):
    return [json.loads(l) for l in path.open()] if path.exists() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=Path, default=Path("records")); ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    preds = {(p["request_id"], p["index"]): p for p in read(a.records / "predictions.jsonl")}
    reviewed = {(f["request_id"], f["index"]): f["reviewed"] for f in read(a.records / "feedback.jsonl")}
    pairs = [(preds[k], v) for k, v in reviewed.items() if k in preds]
    n = len(pairs)
    acc = sum(p["predicted"] == v for p, v in pairs)
    sug = [(p, v) for p, v in pairs if p["decision"] == "SUGGEST"]
    by_chapter = defaultdict(lambda: [0, 0, 0])            # reviewed chapter -> [n, correct, referred]
    for p, v in pairs:
        b = by_chapter[v]; b[0] += 1; b[1] += p["predicted"] == v; b[2] += p["decision"] != "SUGGEST"
    rep = {"predictions_recorded": len(preds), "with_reviewed_reference": n, "without_reference": len(preds) - n,
           "model_versions": dict(Counter(p["model_version"] for p in preds.values())),
           "agreement_all": round(acc / n, 4) if n else None,
           "share_suggested": round(len(sug) / n, 4) if n else None,
           "agreement_when_suggested": round(sum(p["predicted"] == v for p, v in sug) / len(sug), 4) if sug else None,
           "errors_total": n - acc, "errors_referred": sum(p["predicted"] != v and p["decision"] != "SUGGEST" for p, v in pairs),
           "by_reviewed_chapter": {c: {"n": b[0], "agreement": round(b[1] / b[0], 4), "referral_rate": round(b[2] / b[0], 4)}
                                   for c, b in sorted(by_chapter.items())}}
    print(json.dumps(rep, indent=1))
    if a.out: a.out.write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
