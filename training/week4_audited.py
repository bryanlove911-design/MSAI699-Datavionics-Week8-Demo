"""MSAI-699 Week 4 | Datavionics model optimization: audited cross-aircraft experiment.

Task: classify Boeing 747 FAA Service Difficulty Report narratives by reported two-digit JASC/ATA chapter
(nine classes frozen from Week 3). The label is a reported system category, not a verified physical fault.

Protocol
  * Week 3 controls reused unchanged (validated JASC codes, conflicting/duplicate narrative removal,
    training-defined classes, masking of manual references): b747_week3_baseline.py
  * Selection: fit on 2023, validate on 2024 Boeing 747 macro-F1 ONLY.
  * Confirmation: refit selected settings on 2023-2024, score once on 2025 (retrospective; 2025 was studied in Week 3).
  * Cross-aircraft data: Boeing 767 and Airbus A320 (A320 model only) 2023-2024 reports; identical narratives
    with conflicting chapters in the same year are removed, and no text from the 747 data is reused.

Tuning: scikit-learn GridSearchCV with a PredefinedSplit (fit 2023 -> validate 2024) for E1 and E2;
the cross-aircraft search (E5) varies C and the Boeing 747 sample weight on the same split.

Usage: python week4_audited.py --data-dir data --fleet-dir fleet_data --output-dir results
"""
from __future__ import annotations
import argparse, csv, json, pickle, re, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.metrics import make_scorer
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             classification_report, confusion_matrix)
import b747_week3_baseline as w3

SEED = 42
SHORTCUT_WORDS = ["refnum", "srm", "amm", "ipc", "cmm", "iaw", "ref"]   # E4: reference marker + manual-reference words


# ------------------------------------------------------------------ data
def load_747(data_dir: Path):
    records, _ = w3.load_and_validate(data_dir)
    train, test, dedup = w3.clean_duplicates(records)
    labels, class_audit = w3.define_classes_from_training(train, test)
    abbr = w3.load_abbreviations(data_dir / "abbreviations.csv")
    for r in train + test:
        r["x"] = w3.normalize_text(r["raw_text"], abbr, True)
        r["variant"] = "747-8" if r["model"].startswith("7478") else "747-400" if r["model"].startswith("7474") else "other 747"
    return train, test, labels, abbr, dedup, class_audit


def family(make: str, model: str):
    if make == "BOEING" and model.startswith("767"): return "B767"
    if make == "AIRBUS" and re.match(r"^A?320", model): return "A320"
    return None


def load_fleet(fleet_dir: Path, train, test, labels, abbr):
    """Boeing 767 / Airbus A320 reports from the FAA full-year SDR exports (files named SDR-<year>*.csv)."""
    rows, raw = [], defaultdict(int)
    for year in (2023, 2024, 2025):
        path = next(fleet_dir.glob(f"SDR-{year}*.csv"))
        with path.open(newline="", encoding="utf-8-sig", errors="replace") as fh:
            for row in csv.DictReader(fh):
                fam = family(row["AircraftMake"].strip().upper(), row["AircraftModel"].strip().upper())
                if not fam: continue
                raw[year] += 1
                if not re.fullmatch(r"\d{4}", row["JASCCode"].strip()) or not row["Discrepancy"].strip(): continue
                rows.append({"year": year, "family": fam, "key": w3.norm_duplicate(row["Discrepancy"]),
                             "chapter": row["JASCCode"].strip()[:2], "raw": row["Discrepancy"]})
    chapters = defaultdict(set)
    for r in rows: chapters[(r["year"], r["key"])].add(r["chapter"])
    test_keys = {r["raw_key"] for r in test}
    seen = {r["raw_key"] for r in train}
    extra = {2023: [], 2024: []}
    for r in rows:                                    # training-year extras
        if r["year"] == 2025 or len(chapters[(r["year"], r["key"])]) > 1: continue
        if r["key"] in test_keys or r["key"] in seen: continue
        seen.add(r["key"])
        extra[r["year"]].append((w3.normalize_text(r["raw"], abbr, True), r["chapter"] if r["chapter"] in labels else "OTHER"))
    holdout, seen25 = defaultdict(list), set()        # 2025 767/A320 holdouts (never fitted)
    for r in rows:
        if r["year"] != 2025 or len(chapters[(r["year"], r["key"])]) > 1: continue
        if r["key"] in test_keys or r["key"] in seen or r["key"] in seen25: continue
        seen25.add(r["key"])
        holdout[r["family"]].append((w3.normalize_text(r["raw"], abbr, True), r["chapter"] if r["chapter"] in labels else "OTHER"))
    counts = {"raw_767_A320": dict(raw), "raw_2023_2024": raw[2023] + raw[2024],
              "extra_clean_2023": len(extra[2023]), "extra_clean_2024": len(extra[2024]),
              "holdout_2025": {k: len(v) for k, v in holdout.items()}}
    return extra, holdout, counts


# ------------------------------------------------------------------ models
def tfidf(ngram=(1, 1), min_df=1, analyzer="word", preprocessor=None):
    return TfidfVectorizer(ngram_range=ngram, min_df=min_df, sublinear_tf=True, analyzer=analyzer, preprocessor=preprocessor)

def svm(C=1.0):
    return LinearSVC(C=C, class_weight="balanced", random_state=SEED)

def logreg(C=1.0):
    return LogisticRegression(C=C, max_iter=3000, class_weight="balanced", random_state=SEED)

_SHORTCUT = re.compile(r"\b(" + "|".join(SHORTCUT_WORDS) + r")\b")
def drop_shortcuts(text: str) -> str:
    return _SHORTCUT.sub(" ", text.lower())


def metrics(y, p, labels):
    return {"accuracy": float(accuracy_score(y, p)),
            "macro_precision": float(precision_score(y, p, labels=labels, average="macro", zero_division=0)),
            "macro_recall": float(recall_score(y, p, labels=labels, average="macro", zero_division=0)),
            "macro_f1": float(f1_score(y, p, labels=labels, average="macro", zero_division=0))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--fleet-dir", type=Path, default=Path("fleet_data"))
    ap.add_argument("--output-dir", type=Path, default=Path("results"))
    a = ap.parse_args(); out = a.output_dir; out.mkdir(parents=True, exist_ok=True)

    train, test, labels, abbr, dedup, class_audit = load_747(a.data_dir)
    extra, holdout, counts = load_fleet(a.fleet_dir, train, test, labels, abbr)
    X23 = [r["x"] for r in train if r["year"] == 2023]; y23 = [r["target"] for r in train if r["year"] == 2023]
    X24 = [r["x"] for r in train if r["year"] == 2024]; y24 = [r["target"] for r in train if r["year"] == 2024]
    Xtr = [r["x"] for r in train]; ytr = [r["target"] for r in train]
    Xte = [r["x"] for r in test]; yte = [r["target"] for r in test]
    print(f"B747: fit-2023 {len(X23)}, validate-2024 {len(X24)}, test-2025 {len(Xte)}; labels {labels}")
    print(f"B767/A320 extra clean: 2023 {counts['extra_clean_2023']}, 2024 {counts['extra_clean_2024']} "
          f"(raw 2023-2024: {counts['raw_2023_2024']}); 2025 holdouts {counts['holdout_2025']}")

    val = lambda m: float(f1_score(y24, m.fit(X23, y23).predict(X24), labels=labels, average="macro", zero_division=0))
    results, models, preds = [], {}, {}

    def confirm(name, make, settings, val_f1, fit_X=None, fit_y=None, fit_kw=None):
        m = make(); t = time.perf_counter()
        m.fit(fit_X or Xtr, fit_y or ytr, **(fit_kw or {})); fit_s = time.perf_counter() - t
        p = m.predict(Xte); mt = metrics(yte, p, labels)
        results.append({"name": name, "settings": settings, "validated_2024_macro_f1": val_f1, **mt,
                        "fit_seconds": round(fit_s, 3), "model_kb": round(len(pickle.dumps(m)) / 1024)})
        models[name], preds[name] = m, p
        print(f"{name} val {val_f1:.4f} test {mt['macro_f1']:.4f} accuracy {mt['accuracy']:.4f}")

    # E0: Week 3 baseline (unchanged settings)
    e0 = lambda: Pipeline([("t", tfidf((1, 2), 2)), ("c", logreg(1.0))])
    confirm("E0 Week3 baseline", e0, "TF-IDF (1,2), min_df 2; logistic regression C=1", val(e0()))

    # Development data for tuning: fit on 2023, validate on 2024 (one chronological split, PredefinedSplit)
    Xdev, ydev = X23 + X24, y23 + y24
    split = PredefinedSplit([-1] * len(X23) + [0] * len(X24))
    scorer = make_scorer(f1_score, labels=labels, average="macro", zero_division=0)
    def grid_search(pipe, grid):
        gs = GridSearchCV(pipe, grid, scoring=scorer, cv=split, refit=False, n_jobs=1).fit(Xdev, ydev)
        return gs.best_params_, float(gs.best_score_), len(gs.cv_results_["params"])

    # E1: GridSearchCV over 24 logistic-regression settings
    bp, v, n1 = grid_search(Pipeline([("t", tfidf()), ("c", logreg())]),
                            {"c__C": [0.25, 1, 4, 16], "t__ngram_range": [(1, 1), (1, 2)], "t__min_df": [1, 2, 3]})
    C, ng, md = bp["c__C"], bp["t__ngram_range"], bp["t__min_df"]
    confirm("E1 tuned Logistic Regression", lambda: Pipeline([("t", tfidf(ng, md)), ("c", logreg(C))]),
            f"GridSearchCV ({n1} settings): C={C}, ngram={ng}, min_df={md}", v)

    # E2: GridSearchCV over 12 linear-SVM settings
    bp, v, n2 = grid_search(Pipeline([("t", tfidf()), ("c", svm())]),
                            {"c__C": [0.25, 1, 4], "t__ngram_range": [(1, 1), (1, 2)], "t__min_df": [1, 2]})
    C2, ng2, md2 = bp["c__C"], bp["t__ngram_range"], bp["t__min_df"]
    best_svm = lambda: Pipeline([("t", tfidf(ng2, md2)), ("c", svm(C2))])
    confirm("E2 tuned Linear SVM", best_svm, f"GridSearchCV ({n2} settings): C={C2}, ngram={ng2}, min_df={md2}", v)

    # E3: feature engineering: character n-grams within word boundaries
    e3 = lambda: Pipeline([("t", tfidf((3, 5), 2, analyzer="char_wb")), ("c", svm(1.0))])
    confirm("E3 character n-gram SVM", e3, "char_wb 3-5, min_df 2; SVM C=1", val(e3()))

    # E4: feature engineering: remove shortcut tokens (reference marker and manual-reference words)
    e4 = lambda: Pipeline([("t", tfidf(ng2, md2, preprocessor=drop_shortcuts)), ("c", svm(C2))])
    confirm("E4 shortcut-token ablation SVM", e4, f"E2 settings without {SHORTCUT_WORDS}", val(e4()))

    # E5: cross-aircraft training (747 + 767 + A320), 9 settings: C x Boeing 747 sample weight
    Xe23 = [x for x, _ in extra[2023]]; ye23 = [y for _, y in extra[2023]]
    grid = []
    for C in (0.25, 1, 4):
        for w in (1, 2, 4):
            sw = np.r_[np.full(len(X23), float(w)), np.ones(len(Xe23))]
            m = Pipeline([("t", tfidf(ng2, md2)), ("c", svm(C))]).fit(X23 + Xe23, y23 + ye23, c__sample_weight=sw)
            pv = m.predict(X24); vf = float(f1_score(y24, pv, labels=labels, average="macro", zero_division=0))
            grid.append({"C": C, "B747_weight": w, "2024_B747_macro_f1": vf})
            print(f"  C {C} 747 weight {w} 2024 val {vf:.5f}")
    win = max(grid, key=lambda g: g["2024_B747_macro_f1"])
    Xe = Xe23 + [x for x, _ in extra[2024]]; ye = ye23 + [y for _, y in extra[2024]]
    confirm(f"E5 cross-fleet SVM 747 x{win['B747_weight']}", lambda: Pipeline([("t", tfidf(ng2, md2)), ("c", svm(win["C"]))]),
            f"C={win['C']}, 747 weight x{win['B747_weight']}, +{len(Xe)} B767/A320 reports", win["2024_B747_macro_f1"],
            fit_X=Xtr + Xe, fit_y=ytr + ye,
            fit_kw={"c__sample_weight": np.r_[np.full(len(Xtr), float(win["B747_weight"])), np.ones(len(Xe))]})

    # ------------------------------------------------ selection (2024 validation only) and analysis
    sel = max(results, key=lambda r: r["validated_2024_macro_f1"]); name = sel["name"]; model = models[name]; p = preds[name]
    print(f"SELECTED: {name} test macro-F1 {sel['macro_f1']} accuracy {sel['accuracy']}")
    rng = np.random.default_rng(SEED); n = len(yte); ya = np.array(yte); pb = np.array(preds["E0 Week3 baseline"]); ps = np.array(p)
    deltas = []
    for _ in range(1000):
        i = rng.integers(0, n, n)
        deltas.append(f1_score(ya[i], ps[i], labels=labels, average="macro", zero_division=0)
                      - f1_score(ya[i], pb[i], labels=labels, average="macro", zero_division=0))
    gain = {"delta_macro_f1_points": (sel["macro_f1"] - results[0]["macro_f1"]) * 100,
            "bootstrap_percentile_95ci_points": [float(np.percentile(deltas, 2.5)) * 100, float(np.percentile(deltas, 97.5)) * 100],
            "bootstrap_n": 1000, "resampling_unit": "individual SDR narrative; residual dependence possible"}
    variants = {}
    for v_ in ("747-400", "747-8"):
        idx = [i for i, r in enumerate(test) if r["variant"] == v_]
        yy = [yte[i] for i in idx]; pp = [p[i] for i in idx]
        variants[v_] = {"n": len(idx), **metrics(yy, pp, sorted(set(yy)))}
    print("Paired bootstrap:", gain, "variant gap", abs(variants["747-400"]["macro_f1"] - variants["747-8"]["macro_f1"]) * 100)
    rep = classification_report(yte, p, labels=labels, output_dict=True, zero_division=0)
    per_class = [{"ATA": l, "support": int(rep[l]["support"]), "precision": rep[l]["precision"], "recall": rep[l]["recall"], "f1": rep[l]["f1-score"]} for l in labels]
    external = []
    for fam, items in sorted(holdout.items()):
        X = [x for x, _ in items]; y = [l for _, l in items]; pe = model.predict(X)
        external.append({"family": fam, "n": len(items), **metrics(y, pe, sorted(set(y)))})

    # ------------------------------------------------ SHAP (decision-score units) for the selected linear model
    import shap
    vec, clf = model.named_steps["t"], model.named_steps["c"]; vocab = np.array(vec.get_feature_names_out())
    Xtr_m = vec.transform(Xtr + Xe if name.startswith("E5") else Xtr)
    ex = shap.LinearExplainer(clf, Xtr_m)
    i53 = [i for i, r in enumerate(test) if r["target"] == "53"][:150]
    sv = ex.shap_values(vec.transform([Xte[i] for i in i53])); sv = np.stack(sv, -1) if isinstance(sv, list) else sv
    k53 = list(clf.classes_).index("53"); imp = np.abs(sv[:, :, k53]).mean(0); top = imp.argsort()[::-1][:12]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(vocab[top][::-1], imp[top][::-1], color="#2b6cb0"); ax.set_xlabel("mean |SHAP| (decision-score units)")
    ax.set_title("ATA 53: top terms, diagnostic sample of 150 test reports"); fig.tight_layout(); fig.savefig(out / "shap_global_ATA53.png", dpi=170); plt.close(fig)
    local = []
    picks = [i for i, r in enumerate(test) if r["target"] == "27"][:3]
    for i in picks:
        xi = vec.transform([Xte[i]]); s = ex.shap_values(xi); s = np.stack(s, -1) if isinstance(s, list) else s
        k = list(clf.classes_).index(p[i]); contrib = s[0, :, k]; nz = xi.nonzero()[1]
        best = nz[np.argsort(-contrib[nz])][:6]
        local.append({"reported": yte[i], "predicted": p[i], "correct": yte[i] == p[i], "excerpt": test[i]["raw_text"][:180],
                      "top_observed_terms": [(vocab[j], round(float(contrib[j]), 4)) for j in best]})

    # ------------------------------------------------ outputs
    labels_cm = labels; cm = confusion_matrix(yte, p, labels=labels_cm)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7.5, 6)); im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels_cm)), labels_cm, rotation=45, ha="right"); ax.set_yticks(range(len(labels_cm)), labels_cm)
    for r_ in range(len(labels_cm)):
        for c_ in range(len(labels_cm)):
            if cm[r_, c_]: ax.text(c_, r_, cm[r_, c_], ha="center", va="center", fontsize=8, color="white" if cmn[r_, c_] > .5 else "black")
    ax.set_xlabel("Predicted reported ATA chapter"); ax.set_ylabel("Reported ATA chapter"); ax.set_title(f"2025 B747 holdout: {name}")
    fig.colorbar(im); fig.tight_layout(); fig.savefig(out / "confusion_matrix.png", dpi=170); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.5)); xs = np.arange(len(results))
    ax.bar(xs - .2, [r["validated_2024_macro_f1"] for r in results], .4, label="2024 validation (selection)")
    ax.bar(xs + .2, [r["macro_f1"] for r in results], .4, label="2025 test (confirmation)")
    ax.set_xticks(xs, [r["name"].split(" ")[0] for r in results]); ax.set_ylabel("Macro-F1"); ax.set_ylim(.5, .9); ax.legend()
    ax.set_title("Model comparison: selected on 2024, confirmed on 2025"); fig.tight_layout(); fig.savefig(out / "model_comparison.png", dpi=170); plt.close(fig)
    with (out / "model_comparison.csv").open("w", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=list(results[0].keys())); w_.writeheader(); w_.writerows(results)
    with (out / "per_class_metrics.csv").open("w", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=list(per_class[0].keys())); w_.writeheader(); w_.writerows(per_class)
    with (out / "predictions_2025.csv").open("w", newline="") as f:
        w_ = csv.writer(f); w_.writerow(["variant", "reported", "predicted", "baseline_predicted", "excerpt"])
        for r, a_, b_ in zip(test, p, preds["E0 Week3 baseline"]): w_.writerow([r["variant"], r["target"], a_, b_, r["raw_text"][:160]])
    with (out / "selected_model.pkl").open("wb") as f: pickle.dump(model, f)
    json.dump({"selected": name, "selected_metrics": sel, "labels": labels, "data_counts": counts,
               "b747_counts": {"fit_2023": len(X23), "validate_2024": len(X24), "test_2025": len(Xte)},
               "week3_dedup_audit": dedup, "class_audit": class_audit, "cross_fleet_grid": grid, "winner_settings": win,
               "results": results, "winner_gain_vs_week3": gain, "selected_variant_metrics": variants,
               "per_class": per_class, "external_2025_evaluation": external,
               "explainability": {"method": "shap.LinearExplainer on selected linear model; decision-score units",
                                  "ata53_top_terms": [(vocab[j], float(imp[j])) for j in top], "local_cases": local}},
              open(out / "metrics.json", "w"), indent=2, default=str)
    print("Outputs in", out)


if __name__ == "__main__":
    main()
