"""Week 6 follow-up: strict leave-one-operator-out validation.

The Week 6 operator holdout removed a held-out operator's Boeing 747 reports from training but still trained on
that operator's Boeing 767/A320 reports. This script repeats the holdout with the held-out operator removed
from ALL aircraft families, so each fold tests an operator whose reports the model has never seen.
Development data only (2023-2024). Writes results/week6/strict_operator_holdout.json.

Usage: python training/week6_strict_operator_holdout.py --data-dir data --fleet-dir fleet_data --out results/week6
"""
from __future__ import annotations
import argparse, collections, csv, json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import b747_week3_baseline as w3   # noqa: E402
import week4_audited as w4         # noqa: E402
import week6_evaluation as w6      # noqa: E402

BIG = ["UIEA", "IPXA", "KCSA", "P5CA", "U2RA"]


def fleet_operators(fleet_dir: Path, abbr):
    """Map (year, normalized text) of each B767/A320 report to the operator designators that filed it."""
    ops = collections.defaultdict(set)
    for year in (2023, 2024):
        path = next(fleet_dir.glob(f"SDR-{year}*.csv"))
        with path.open(newline="", encoding="utf-8-sig", errors="replace") as fh:
            for row in csv.DictReader(fh):
                if not w4.family(row["AircraftMake"].strip().upper(), row["AircraftModel"].strip().upper()): continue
                if not row["Discrepancy"].strip(): continue
                ops[(year, w3.normalize_text(row["Discrepancy"], abbr, True))].add(row["OperatorDesignator"].strip() or "UNKNOWN")
    return ops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data")); ap.add_argument("--fleet-dir", type=Path, default=Path("fleet_data"))
    ap.add_argument("--out", type=Path, default=Path("results/week6"))
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    train, test, labels, abbr, extra, _ = w6.load(a.data_dir, a.fleet_dir)
    fops = fleet_operators(a.fleet_dir, abbr)
    ex = [(x, l, fops.get((yr, x), {"UNKNOWN"})) for yr in (2023, 2024) for x, l in extra[yr]]
    X = [r["x"] for r in train]; y = np.array([r["target"] for r in train])
    grp = np.array([r["operator"] if r["operator"] in BIG else "SMALL/UNKNOWN" for r in train])
    small_ops = {r["operator"] for r in train if r["operator"] not in BIG}
    folds, pb_l, pb_s, pa = [], np.empty(len(y), object), np.empty(len(y), object), np.empty(len(y), object)
    for g in sorted(set(grp)):
        held = small_ops if g == "SMALL/UNKNOWN" else {g}
        te = np.where(grp == g)[0]; tr = np.where(grp != g)[0]
        Xtr = [X[i] for i in tr]; ytr = list(y[tr]); Xte = [X[i] for i in te]
        lenient = [(x, l) for x, l, _ in ex]
        strict = [(x, l) for x, l, o in ex if not (o & held)]
        ml = w6.fit_b(Xtr, ytr, [x for x, _ in lenient], [l for _, l in lenient])
        ms = w6.fit_b(Xtr, ytr, [x for x, _ in strict], [l for _, l in strict])
        pb_l[te] = ml.predict(Xte); pb_s[te] = ms.predict(Xte); pa[te] = w6.baseline().fit(Xtr, ytr).predict(Xte)
        present = sorted(set(y[te]))
        folds.append({"held_out": g, "n_747": int(len(te)), "auxiliary_removed": len(lenient) - len(strict),
                      "lenient_macro_f1": w6.mf1(y[te], pb_l[te], present), "strict_macro_f1": w6.mf1(y[te], pb_s[te], present),
                      "baseline_macro_f1": w6.mf1(y[te], pa[te], present),
                      "strict_accuracy": float(accuracy_score(y[te], pb_s[te]))})
        print(f"{g:14s} n={len(te):4d} aux removed {folds[-1]['auxiliary_removed']:5d}  lenient {folds[-1]['lenient_macro_f1']:.3f}  "
              f"strict {folds[-1]['strict_macro_f1']:.3f}  baseline {folds[-1]['baseline_macro_f1']:.3f}")
    res = {"note": "Strict = held-out operator excluded from Boeing 747 AND Boeing 767/A320 training data.",
           "auxiliary_with_unknown_operator": sum(1 for _, _, o in ex if o == {"UNKNOWN"}), "folds": folds,
           "pooled_lenient_macro_f1": w6.mf1(y, pb_l, labels), "pooled_strict_macro_f1": w6.mf1(y, pb_s, labels),
           "pooled_baseline_macro_f1": w6.mf1(y, pa, labels),
           "pooled_strict_accuracy": float(accuracy_score(y, pb_s)),
           "strict_better_than_baseline_folds": int(sum(f["strict_macro_f1"] > f["baseline_macro_f1"] for f in folds)),
           "paired_strict_vs_baseline": w6.mcnemar(pa == y, pb_s == y)}
    (a.out / "strict_operator_holdout.json").write_text(json.dumps(res, indent=2))
    print(f"pooled macro-F1: lenient {res['pooled_lenient_macro_f1']:.4f}  strict {res['pooled_strict_macro_f1']:.4f}  "
          f"baseline {res['pooled_baseline_macro_f1']:.4f}  strict acc {res['pooled_strict_accuracy']:.4f}")


if __name__ == "__main__":
    main()
