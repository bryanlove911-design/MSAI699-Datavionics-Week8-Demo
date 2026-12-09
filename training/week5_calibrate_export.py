"""MSAI-699 Week 5 | Datavionics: deployment preparation for the Week 4 selected model.

Steps (no new model selection; the Week 4 E5 model is deployed as-is):
  1. Export the selected scikit-learn pipeline to a pickle-free artifact (JSON vocabulary + NPZ weights)
     and prove the export reproduces every Week 4 prediction exactly.
  2. Choose the "refer to technician" (abstention) threshold on 2024 validation ONLY, using a model with the
     selected settings fitted on 2023 data (747 + 767/A320), so 2025 is never used to set the threshold.
  3. Report, once, what that threshold does on the 2025 747 test set and the 2025 767/A320 holdouts:
     coverage, accuracy on accepted suggestions, referral rate by class and by 747 variant (bias check).

Usage: python training/week5_calibrate_export.py --data-dir data --fleet-dir fleet_data --model model/selected_model.pkl --out model --results results
"""
from __future__ import annotations
import argparse, hashlib, json, pickle, re, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import week4_audited as w4
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.engine import Engine

TARGET_ACCEPTED_ACCURACY = 0.95   # policy: suggestions shown to a technician should be right >= 95% of the time on validation


def margin(scores):
    s = np.sort(scores, axis=1)
    return s[:, -1] - s[:, -2]


def choose_threshold(m, correct, target):
    """Smallest margin threshold whose accepted-set accuracy on validation reaches the target (max coverage)."""
    order = np.argsort(-m); c = correct[order]; acc = np.cumsum(c) / np.arange(1, len(c) + 1)
    ok = np.where(acc >= target)[0]
    if len(ok) == 0: return float(m.max()) + 1e-9
    k = ok.max()                                   # largest accepted set still meeting the target
    return float(m[order][k])


def summarize(m, correct, thr, groups=None):
    acc_mask = m >= thr
    out = {"n": int(len(m)), "coverage": float(acc_mask.mean()), "referred": int((~acc_mask).sum()),
           "accuracy_all": float(correct.mean()),
           "accuracy_accepted": float(correct[acc_mask].mean()) if acc_mask.any() else None,
           "accuracy_referred": float(correct[~acc_mask].mean()) if (~acc_mask).any() else None,
           "errors_caught_by_referral": int((~correct & ~acc_mask).sum()), "errors_total": int((~correct).sum())}
    if groups is not None:
        out["by_group"] = {}
        for g in sorted(set(groups)):
            idx = np.array([x == g for x in groups])
            out["by_group"][g] = {"n": int(idx.sum()), "referral_rate": float((~acc_mask[idx]).mean()),
                                  "accuracy_accepted": float(correct[idx & acc_mask].mean()) if (idx & acc_mask).any() else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data")); ap.add_argument("--fleet-dir", type=Path, default=Path("fleet_data"))
    ap.add_argument("--model", type=Path, default=Path("model/selected_model.pkl"))
    ap.add_argument("--out", type=Path, default=Path("model")); ap.add_argument("--results", type=Path, default=Path("results"))
    a = ap.parse_args(); a.results.mkdir(exist_ok=True, parents=True)

    train, test, labels, abbr, _, _ = w4.load_747(a.data_dir)
    extra, holdout, _ = w4.load_fleet(a.fleet_dir, train, test, labels, abbr)
    X23 = [r["x"] for r in train if r["year"] == 2023]; y23 = [r["target"] for r in train if r["year"] == 2023]
    X24 = [r["x"] for r in train if r["year"] == 2024]; y24 = np.array([r["target"] for r in train if r["year"] == 2024])
    Xte = [r["x"] for r in test]; yte = np.array([r["target"] for r in test])
    raw_te = [r["raw_text"] for r in test]

    # ---- 1. pickle-free export of the Week 4 selected model + exactness check
    model = pickle.load(open(a.model, "rb")); vec, clf = model.named_steps["t"], model.named_steps["c"]
    vocab = {k: int(v) for k, v in vec.vocabulary_.items()}
    np.savez_compressed(a.out / "weights.npz", idf=vec.idf_.astype(np.float64), coef=clf.coef_.astype(np.float64),
                        intercept=clf.intercept_.astype(np.float64))
    json.dump({"vocabulary": vocab, "classes": [str(c) for c in clf.classes_]}, open(a.out / "vocab.json", "w"))
    eng = Engine.load(a.out)
    p_sk = model.predict(Xte); s_sk = model.decision_function(Xte)
    s_en = eng.scores_normalized(Xte); p_en = eng.classes[s_en.argmax(1)]
    # end-to-end path: raw narrative -> service preprocessing -> prediction
    p_raw = eng.classes[eng.scores(raw_te).argmax(1)]
    exact = {"predictions_identical": bool((p_sk == p_en).all()), "raw_text_path_identical": bool((p_raw == p_sk).all()),
             "max_abs_score_diff": float(np.abs(s_sk - s_en).max()), "n": len(Xte)}
    print("export check:", exact)
    assert exact["predictions_identical"] and exact["raw_text_path_identical"]

    # ---- 2. abstention threshold on 2024 validation (selected settings, fitted on 2023 only)
    Xe23 = [x for x, _ in extra[2023]]; ye23 = [y for _, y in extra[2023]]
    win_C, win_w = 0.25, 1.0
    from sklearn.pipeline import Pipeline
    m23 = Pipeline([("t", w4.tfidf((1, 1), 1)), ("c", w4.svm(win_C))]).fit(
        X23 + Xe23, y23 + ye23, c__sample_weight=np.r_[np.full(len(X23), win_w), np.ones(len(Xe23))])
    sv = m23.decision_function(X24); pv = m23.classes_[sv.argmax(1)]; mv = margin(sv); cv = pv == y24
    thr = choose_threshold(mv, cv, TARGET_ACCEPTED_ACCURACY)
    curve = []
    for t in np.round(np.arange(0, 1.01, 0.05), 2):
        k = mv >= t; curve.append({"threshold": float(t), "coverage": float(k.mean()), "accuracy_accepted": float(cv[k].mean()) if k.any() else None})
    val = summarize(mv, cv, thr)
    print(f"threshold {thr:.4f} | 2024 validation coverage {val['coverage']:.3f} accepted acc {val['accuracy_accepted']:.4f}")

    # ---- 3. one-time 2025 confirmation with the deployed (2023-2024) model
    mt = margin(s_sk); ct = p_sk == yte
    test_sum = summarize(mt, ct, thr, groups=[r["variant"] for r in test])
    by_class = summarize(mt, ct, thr, groups=list(yte))["by_group"]
    ext = {}
    for fam, items in sorted(holdout.items()):
        X = [x for x, _ in items]; y = np.array([l for _, l in items]); s = model.decision_function(X)
        ext[fam] = summarize(margin(s), model.classes_[s.argmax(1)] == y, thr)
    # out-of-vocabulary rate: a simple drift signal the service also reports per request
    oov = lambda texts: float(np.mean([eng.oov_rate(t) for t in texts]))
    v23 = m23.named_steps["t"].vocabulary_     # one-year-ahead analogue: 2023-fit vocabulary vs 2024 reports
    oov23 = float(np.mean([(lambda t: sum(w not in v23 for w in t) / len(t) if t else 0.0)(re.findall(r"(?u)\b\w\w+\b", x)) for x in X24]))
    drift = {"oov_2024_val_vs_2023_vocab": oov23, "oov_2025_747": oov(Xte),
             **{f"oov_2025_{fam}": oov([x for x, _ in items]) for fam, items in holdout.items()}}

    sha = hashlib.sha256((a.out / "weights.npz").read_bytes() + (a.out / "vocab.json").read_bytes()).hexdigest()
    cfg = {"model_name": "datavionics-sdr-ata-classifier", "model_version": "wk4-E5-svm-C0.25",
           "artifact_sha256": sha, "labels": labels, "refer_threshold_margin": thr,
           "threshold_policy": f"smallest decision margin (top1 - top2) whose 2024-validation accepted accuracy >= {TARGET_ACCEPTED_ACCURACY}",
           "training_data": "FAA SDR 2023-2024: Boeing 747 (2,469) + Boeing 767/Airbus A320 (17,338)"}
    json.dump(cfg, open(a.out / "config.json", "w"), indent=2)
    report = {"export_check": exact, "threshold": thr, "target_accepted_accuracy": TARGET_ACCEPTED_ACCURACY,
              "validation_2024": val, "validation_curve": curve, "test_2025_b747": test_sum, "test_2025_by_class": by_class,
              "external_2025": ext, "drift_oov": drift, "artifact_sha256": sha,
              "artifact_bytes": {"weights.npz": (a.out / "weights.npz").stat().st_size, "vocab.json": (a.out / "vocab.json").stat().st_size,
                                 "selected_model.pkl": a.model.stat().st_size}}
    json.dump(report, open(a.results / "calibration_report.json", "w"), indent=2)
    print(json.dumps({k: report[k] for k in ("test_2025_b747", "external_2025", "drift_oov")}, indent=1))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ts = [c["threshold"] for c in curve]
    ax.plot(ts, [c["coverage"] for c in curve], label="coverage (share auto-suggested)", color="#2b6cb0")
    ax.plot(ts, [c["accuracy_accepted"] for c in curve], label="accuracy of accepted suggestions", color="#c05621")
    ax.axvline(thr, ls="--", color="gray"); ax.text(thr + .01, .62, f"chosen {thr:.2f}", fontsize=8)
    ax.set_xlabel("decision-margin threshold (top-1 minus top-2 SVM score)"); ax.set_ylim(.55, 1.0); ax.legend(fontsize=8, loc="lower left")
    ax.set_title("Refer-to-technician threshold, 2024 validation only"); fig.tight_layout(); fig.savefig(a.results / "abstention_curve.png", dpi=170)


if __name__ == "__main__":
    main()
