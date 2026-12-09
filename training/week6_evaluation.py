"""MSAI 699 Week 6 | Datavionics SDR knowledge service: testing, error analysis, and reliability evaluation.

What this script does (all outputs go to results/week6/ and, if MLflow is installed, to a local MLflow store):
  1. Cross-validation on DEVELOPMENT data only (Boeing 747, 2023-2024; B767/A320 extras used for training only):
       random stratified 5-fold (naive), tail-grouped 5-fold, leave-one-operator-out, and the 2023 -> 2024 time split.
     Each scheme compares the Week 3 baseline (A) with the selected Week 4 SVM (B) on the same reports (paired).
  2. Paired offline A/B comparison on the 2025 test set (retrospective; already used in Weeks 4-5): McNemar exact test.
  3. Error analysis of the deployed model on 2025: per-class metrics, confusion matrix, a failure taxonomy for all
     errors, and a case file for every error that escaped the referral rule.
  4. Reliability: candidate referral rules chosen on development data only (out-of-fold margins), then evaluated once
     on 2025; robustness of predictions to perturbed narratives (typos, dropped words, case, manual references).

Usage:  python training/week6_evaluation.py --data-dir data --fleet-dir fleet_data --model-dir model --out results/week6
"""
from __future__ import annotations
import argparse, collections, csv, json, pickle, random, re, sys, time
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import b747_week3_baseline as w3          # noqa: E402
import week4_audited as w4                # noqa: E402

SEED = 42
C_SEL, W747 = 0.25, 1.0                    # Week 4 selected settings (E5)
TARGETS = (0.95, 0.97)                     # accepted-suggestion accuracy targets for referral thresholds
BOUNDARY = {"27", "52", "53", "55", "57"}  # airframe structure, doors, flight-control surfaces: physically adjacent chapters
GENERIC_JASC = re.compile(r"^(\d\d00|5100|0500)$")
JOB_REF = re.compile(r"\b(EO[- ]?\d{3,}|SB\s*\d{3}-\d{2}-\d{3,4})", re.I)   # engineering orders, service bulletins


# ----------------------------------------------------------------------------- data
def load(data_dir: Path, fleet_dir: Path):
    train, test, labels, abbr, _, _ = w4.load_747(data_dir)
    extra, holdout, _ = w4.load_fleet(fleet_dir, train, test, labels, abbr)
    meta = {}
    for y in (2023, 2024, 2025):
        with (data_dir / f"SDR-{y}-B747-extracted.csv").open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                meta.setdefault((y, w3.norm_duplicate(row["Discrepancy"])), row)
    for r in train + test:
        m = meta[(r["year"], r["raw_key"])]
        r["operator"] = m["OperatorDesignator"].strip() or "UNKNOWN"
        r["tail"] = m["RegistryNNumber"].strip() or f"UNK-{r['raw_key'][:8]}"
    return train, test, labels, abbr, extra, holdout


def baseline():                                       # A: Week 3 baseline (747 data only)
    return Pipeline([("t", w4.tfidf((1, 2), 2)), ("c", w4.logreg(1.0))])


def selected():                                       # B: Week 4 selected cross-aircraft SVM
    return Pipeline([("t", w4.tfidf((1, 1), 1)), ("c", w4.svm(C_SEL))])


def fit_b(X747, y747, Xe, ye):
    m = selected()
    return m.fit(X747 + Xe, y747 + ye, c__sample_weight=np.r_[np.full(len(X747), W747), np.ones(len(Xe))])


def margin(scores):
    s = np.sort(scores, axis=1); return s[:, -1] - s[:, -2]


def mf1(y, p, labels):
    return float(f1_score(y, p, labels=labels, average="macro", zero_division=0))


def mcnemar(a_ok, b_ok):
    n01 = int((a_ok & ~b_ok).sum()); n10 = int((~a_ok & b_ok).sum())
    p = binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {"both_correct": int((a_ok & b_ok).sum()), "A_only_correct": n01, "B_only_correct": n10,
            "both_wrong": int((~a_ok & ~b_ok).sum()), "exact_mcnemar_p": float(p)}


# ----------------------------------------------------------------------------- 1. cross-validation (development only)
def cross_validation(train, labels, extra):
    X = [r["x"] for r in train]; y = np.array([r["target"] for r in train])
    years = np.array([r["year"] for r in train])
    Xe = [x for yr in (2023, 2024) for x, _ in extra[yr]]; ye = [l for yr in (2023, 2024) for _, l in extra[yr]]
    big = {"UIEA", "IPXA", "KCSA", "P5CA", "U2RA"}
    ops = np.array([r["operator"] if r["operator"] in big else "SMALL/UNKNOWN" for r in train])
    tails = np.array([r["tail"] for r in train])
    schemes = {
        "random_stratified_5fold": list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y)),
        "tail_grouped_5fold": list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, tails)),
        "leave_one_operator_out": list(LeaveOneGroupOut().split(X, y, ops)),
        "time_2023_to_2024": [(np.where(years == 2023)[0], np.where(years == 2024)[0])],
    }
    out, oof_margin = {}, None
    for name, folds in schemes.items():
        pa = np.empty(len(y), dtype=object); pb = np.empty(len(y), dtype=object); mb = np.full(len(y), np.nan)
        fold_rows = []
        for k, (tr, te) in enumerate(folds):
            Xtr = [X[i] for i in tr]; ytr = list(y[tr]); Xte = [X[i] for i in te]
            if name.startswith("time"):                 # chronological: only 2023 extras are available
                Xe_, ye_ = [x for x, _ in extra[2023]], [l for _, l in extra[2023]]
            else:
                Xe_, ye_ = Xe, ye
            ma = baseline().fit(Xtr, ytr); mb_ = fit_b(Xtr, ytr, Xe_, ye_)
            pa[te] = ma.predict(Xte); s = mb_.decision_function(Xte)
            pb[te] = mb_.classes_[s.argmax(1)]; mb[te] = margin(s)
            present = sorted(set(y[te]))
            fold_rows.append({"fold": k, "n": int(len(te)),
                              "group": str(ops[te][0]) if name == "leave_one_operator_out" else None,
                              "A_macro_f1": mf1(y[te], pa[te], present), "B_macro_f1": mf1(y[te], pb[te], present),
                              "A_accuracy": float(accuracy_score(y[te], pa[te])), "B_accuracy": float(accuracy_score(y[te], pb[te]))})
        idx = np.concatenate([te for _, te in folds])
        res = {"n_evaluated": int(len(idx)), "folds": fold_rows,
               "pooled_A_macro_f1": mf1(y[idx], pa[idx], labels), "pooled_B_macro_f1": mf1(y[idx], pb[idx], labels),
               "pooled_A_accuracy": float(accuracy_score(y[idx], pa[idx])), "pooled_B_accuracy": float(accuracy_score(y[idx], pb[idx])),
               "fold_B_macro_f1_mean": float(np.mean([f["B_macro_f1"] for f in fold_rows])),
               "fold_B_macro_f1_sd": float(np.std([f["B_macro_f1"] for f in fold_rows], ddof=1)) if len(fold_rows) > 1 else None,
               "fold_B_minus_A_mean": float(np.mean([f["B_macro_f1"] - f["A_macro_f1"] for f in fold_rows])),
               "folds_B_better": int(sum(f["B_macro_f1"] > f["A_macro_f1"] for f in fold_rows)),
               "paired_correctness": mcnemar(pa[idx] == y[idx], pb[idx] == y[idx])}
        out[name] = res
        if name == "tail_grouped_5fold":
            oof_margin = {"margin": mb, "pred": pb, "y": y}
        print(f"[CV] {name:26s} A {res['pooled_A_macro_f1']:.4f}  B {res['pooled_B_macro_f1']:.4f}  "
              f"B acc {res['pooled_B_accuracy']:.4f}  B better in {res['folds_B_better']}/{len(fold_rows)} folds")
    return out, oof_margin


# ----------------------------------------------------------------------------- referral rules (development only)
def threshold_for(m, ok, target):
    order = np.argsort(-m); acc = np.cumsum(ok[order]) / np.arange(1, len(m) + 1)
    good = np.where(acc >= target)[0]
    return float(m[order][good.max()]) if len(good) else float(m.max() + 1e-9)


def boundary_pair(top1, top2):
    return top1 in BOUNDARY and top2 in BOUNDARY


def apply_rule(rule, scores, classes):
    o = np.argsort(-scores, axis=1); t1 = classes[o[:, 0]]; t2 = classes[o[:, 1]]; m = margin(scores)
    refer = m < rule["margin"]
    if rule.get("boundary_margin") is not None:
        bp = np.array([boundary_pair(a, b) for a, b in zip(t1, t2)])
        refer |= bp & (m < rule["boundary_margin"])
    return refer, t1


def rule_stats(refer, pred, y):
    ok = pred == y; acc = ~refer
    return {"n": int(len(y)), "coverage": float(acc.mean()),
            "non_referred_accuracy": float(ok[acc].mean()) if acc.any() else None,
            "non_referred_error_rate": float((~ok[acc]).mean()) if acc.any() else None,
            "errors_total": int((~ok).sum()), "errors_not_referred": int((~ok & acc).sum()),
            "suggested_correct": int((ok & acc).sum()), "suggested": int(acc.sum())}


def development_rules(oof, week5_threshold):
    """Candidate referral rules. Thresholds are set on tail-grouped out-of-fold (OOF) margins of 2023-2024 data,
    produced by models trained like the deployed one (2023-2024 + extras), which removes the Week 5 transfer
    from a 2023-only model. Selection criterion fixed in advance: fewest development escaped errors among rules
    with development coverage >= 0.65 and development non-referred accuracy >= 0.97."""
    m, p, y = oof["margin"], oof["pred"], oof["y"]; ok = p == y
    rules = [{"id": "R0", "desc": "Week 5 rule: margin threshold from 2023-only model, 95% target", "margin": week5_threshold}]
    for tgt in TARGETS:
        rules.append({"id": f"R{len(rules)}", "desc": f"OOF margin threshold, {int(tgt * 100)}% target", "margin": threshold_for(m, ok, tgt)})
    # R3: boundary-pair rule on top of R2. Extra referral when the top two chapters are adjacent airframe chapters
    # (structure, doors, flight-control surfaces) and the margin is below a second threshold. The second threshold is
    # the value, on development OOF data, that catches the most escaped errors while adding at most 5 percentage
    # points of referrals.
    base = rules[2]["margin"]; base_refer = m < base; best = None
    for bm in np.round(np.arange(base, base + 2.01, 0.05), 3):
        refer = base_refer | (oof["boundary"] & (m < bm))
        if refer.mean() - base_refer.mean() > 0.05: break
        caught = int((~ok & refer & ~base_refer).sum())
        if best is None or caught > best[1]: best = (float(bm), caught)
    rules.append({"id": "R3", "desc": "R2 + boundary-pair rule (adjacent airframe chapters)", "margin": base, "boundary_margin": best[0]})
    dev = {}
    for r in rules:
        refer = m < r["margin"]
        if r.get("boundary_margin") is not None:
            refer |= oof["boundary"] & (m < r["boundary_margin"])
        dev[r["id"]] = rule_stats(refer, p, y)
    # selection criterion (fixed before any 2025 evaluation of R3): fewest development escaped errors among rules with
    # development coverage >= 0.65 and development non-referred accuracy >= 0.97
    eligible = [r for r in rules if dev[r["id"]]["coverage"] >= 0.65 and dev[r["id"]]["non_referred_accuracy"] >= 0.97]
    chosen = min(eligible, key=lambda r: (dev[r["id"]]["errors_not_referred"], -dev[r["id"]]["coverage"]))
    return rules, dev, chosen["id"]


# ----------------------------------------------------------------------------- error analysis helpers
def job_refs(text):
    return {re.sub(r"\s+", "", t.upper()) for t in JOB_REF.findall(text)}


def failure_category(true, pred, jasc, ntok):
    if GENERIC_JASC.match(jasc): return "general or catch-all recorded code"
    if true in BOUNDARY and pred in BOUNDARY: return "adjacent airframe chapter boundary"
    if "OTHER" in (true, pred): return "OTHER-class confusion"
    if ntok <= 8: return "short, low-information narrative"
    return "other system confusion"


NOTES = {
    "general or catch-all recorded code": "Recorded JASC code is a general heading; the narrative names a specific system, so the prediction may be defensible. Label granularity, not verified model fault.",
    "adjacent airframe chapter boundary": "Damage or repair on a part that sits between two chapters (e.g., door vs. fuselage, structure vs. flight-control surface). Coding convention ambiguous.",
    "OTHER-class confusion": "Report belongs to, or was predicted as, the catch-all OTHER class; vocabulary overlaps a modeled chapter.",
    "short, low-information narrative": "Too little text to separate chapters.",
    "other system confusion": "Narrative shares vocabulary with another system chapter.",
}


def perturb(text, kind, rng):
    words = text.split()
    if kind == "lowercase": return text.lower()
    if kind == "manual_reference_removed": return w3.REFERENCE.sub(" ", text) if hasattr(w3, "REFERENCE") else text
    if kind == "typos_10pct":
        out = []
        for w in words:
            if len(w) > 3 and rng.random() < 0.10:
                i = rng.randrange(len(w) - 1); w = w[:i] + w[i + 1] + w[i] + w[i + 2:]
            out.append(w)
        return " ".join(out)
    if kind == "drop_20pct_words":
        kept = [w for w in words if rng.random() >= 0.20]
        return " ".join(kept) if kept else text
    if kind == "first_sentence_only":
        return re.split(r"(?<=\.)\s", text, maxsplit=1)[0]
    raise ValueError(kind)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data")); ap.add_argument("--fleet-dir", type=Path, default=Path("fleet_data"))
    ap.add_argument("--model-dir", type=Path, default=Path("model")); ap.add_argument("--out", type=Path, default=Path("results/week6"))
    ap.add_argument("--update-config", action="store_true", help="write the chosen referral rule into model/config.json")
    ap.add_argument("--mlflow-uri", default=None, help="e.g. sqlite:///results/week6/mlflow.db (default: skip MLflow)")
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    np.random.seed(SEED); random.seed(SEED)

    train, test, labels, abbr, extra, holdout = load(a.data_dir, a.fleet_dir)
    cfg = json.loads((a.model_dir / "config.json").read_text())
    # Week 5 rule (R0) comes from the Week 5 calibration record, not from config.json, which this script may update
    week5_thr = json.loads((a.out.parent / "calibration_report.json").read_text())["threshold"]
    print(f"development 747 reports {len(train)} (2023-2024), test 747 reports {len(test)} (2025), labels {labels}")

    # 1. cross-validation (development only)
    cv, oof = cross_validation(train, labels, extra)
    # boundary flags for OOF rows need top-2 classes: refit tail-grouped OOF scores (same folds) to store them
    X = [r["x"] for r in train]; y = np.array([r["target"] for r in train]); tails = np.array([r["tail"] for r in train])
    Xe = [x for yr in (2023, 2024) for x, _ in extra[yr]]; ye = [l for yr in (2023, 2024) for _, l in extra[yr]]
    bflag = np.zeros(len(y), dtype=bool)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, tails):
        m_ = fit_b([X[i] for i in tr], list(y[tr]), Xe, ye); s = m_.decision_function([X[i] for i in te])
        o = np.argsort(-s, 1); bflag[te] = [boundary_pair(m_.classes_[i], m_.classes_[j]) for i, j in o[:, :2]]
    oof["boundary"] = bflag

    # 2-4 use the deployed model (fitted on all development data, Week 4)
    model = pickle.load(open(a.model_dir / "selected_model.pkl", "rb")); classes = model.classes_
    Xte = [r["x"] for r in test]; yte = np.array([r["target"] for r in test]); S = model.decision_function(Xte)
    pred = classes[S.argmax(1)]; mte = margin(S); ok = pred == yte

    # 2. paired offline A/B on 2025 (retrospective)
    base = baseline().fit(X, list(y)); pa = base.predict(Xte)
    ab = {"note": "Retrospective paired comparison on the 2025 set already reported in Weeks 4-5; not a randomized operational A/B test.",
          "A": {"accuracy": float(accuracy_score(yte, pa)), "macro_f1": mf1(yte, pa, labels)},
          "B": {"accuracy": float(ok.mean()), "macro_f1": mf1(yte, pred, labels)}, **mcnemar(pa == yte, ok)}
    print(f"[A/B 2025] A acc {ab['A']['accuracy']:.4f} B acc {ab['B']['accuracy']:.4f} McNemar p {ab['exact_mcnemar_p']:.2e}")

    # 3. error analysis (deployed rule R0)
    rep = classification_report(yte, pred, labels=labels, output_dict=True, zero_division=0)
    per_class = [{"ata": l, "support": int(rep[l]["support"]), "precision": round(rep[l]["precision"], 4),
                  "recall": round(rep[l]["recall"], 4), "f1": round(rep[l]["f1-score"], 4)} for l in labels]
    cm = confusion_matrix(yte, pred, labels=labels)
    pairs = collections.Counter((t, p) for t, p in zip(yte, pred) if t != p).most_common(10)
    refer0 = mte < week5_thr
    job_count = collections.Counter(j for r in test for j in job_refs(r["raw_text"]))
    order = np.argsort(-S, axis=1)
    rows = []
    for i in np.where(~ok)[0]:
        r = test[i]; ntok = len(r["x"].split())
        jobs = sorted(j for j in job_refs(r["raw_text"]) if job_count[j] > 1)
        cat = failure_category(yte[i], pred[i], r["jasc_full"], ntok)
        rows.append({"index": int(i), "operator": r["operator"], "variant": r["variant"], "recorded_jasc": r["jasc_full"],
                     "recorded_class": yte[i], "predicted": pred[i], "second": classes[order[i, 1]],
                     "rank_of_recorded": int(list(classes[order[i]]).index(yte[i]) + 1),
                     "margin": round(float(mte[i]), 3), "referred": bool(refer0[i]), "tokens": ntok,
                     "repeated_job_reference": ";".join(jobs), "failure_category": cat,
                     "reviewer_note (interpretation, not verified cause)": NOTES[cat],
                     "narrative_excerpt": re.sub(r"\s+", " ", r["raw_text"])[:180]})
    tax = {}
    for r in rows:
        t = tax.setdefault(r["failure_category"], {"errors": 0, "escaped": 0, "repeated_job": 0})
        t["errors"] += 1; t["escaped"] += (not r["referred"]); t["repeated_job"] += bool(r["repeated_job_reference"])
    print("[errors] taxonomy:", json.dumps(tax))

    # 4a. reliability: referral rules (dev-selected), evaluated once on 2025 and on B767/A320 holdouts
    rules, dev_stats, chosen = development_rules(oof, week5_thr)
    test_stats, ext_stats = {}, {}
    for r in rules:
        ref, t1 = apply_rule(r, S, classes); test_stats[r["id"]] = rule_stats(ref, t1, yte)
        ext_stats[r["id"]] = {}
        for fam, items in sorted(holdout.items()):
            Xh = [x for x, _ in items]; yh = np.array([l for _, l in items]); Sh = model.decision_function(Xh)
            rh, th = apply_rule(r, Sh, classes); ext_stats[r["id"]][fam] = rule_stats(rh, th, yh)
    for r in rules:
        d, t = dev_stats[r["id"]], test_stats[r["id"]]
        print(f"[rule {r['id']}] dev cov {d['coverage']:.3f} acc {d['non_referred_accuracy']:.4f} esc {d['errors_not_referred']} | "
              f"2025 cov {t['coverage']:.3f} acc {t['non_referred_accuracy']:.4f} esc {t['errors_not_referred']}  {r['desc']}")
    print("[rule] chosen on development data:", chosen)
    chosen_rule = next(r for r in rules if r["id"] == chosen)
    ref_c, _ = apply_rule(chosen_rule, S, classes)
    for r in rows:
        r["referred_by_chosen_rule"] = bool(ref_c[r["index"]])
    with (a.out / "errors_2025.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with (a.out / "escaped_errors_2025.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows([r for r in rows if not r["referred"]])
    sub = {}
    for key, vals in (("variant", [r["variant"] for r in test]), ("operator", [r["operator"] for r in test]), ("class", list(yte))):
        sub[key] = {}
        for g in sorted(set(vals)):
            k = np.array([v == g for v in vals])
            sub[key][g] = {"n": int(k.sum()), "accuracy": float(ok[k].mean()),
                           "referral_rate_R0": float(refer0[k].mean()), "referral_rate_chosen": float(ref_c[k].mean()),
                           "escaped_R0": int((~ok & ~refer0 & k).sum()), "escaped_chosen": int((~ok & ~ref_c & k).sum())}

    # 4b. robustness to perturbed narratives (deployed model, 2025)
    rng = random.Random(SEED); robust = {}
    for kind in ("lowercase", "manual_reference_removed", "typos_10pct", "drop_20pct_words", "first_sentence_only"):
        Xp = [w3.normalize_text(perturb(r["raw_text"], kind, rng), abbr, True) for r in test]
        Sp = model.decision_function(Xp); pp = classes[Sp.argmax(1)]; flips = pp != pred
        rp, _ = apply_rule(chosen_rule, Sp, classes)
        robust[kind] = {"prediction_changed": float(flips.mean()), "accuracy": float((pp == yte).mean()),
                        "changed_and_wrong_not_referred": int((flips & (pp != yte) & ~rp).sum())}
        print(f"[robust] {kind:26s} changed {flips.mean():.3%} acc {(pp == yte).mean():.4f}")

    # figures
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 5.2)); ax.imshow(np.log1p(cm), cmap="Blues")
    ax.set_xticks(range(len(labels)), labels); ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="white" if cm[i, j] > 100 else "black")
    ax.set_xlabel("Predicted chapter"); ax.set_ylabel("Recorded chapter"); ax.set_title("2025 Boeing 747 confusion matrix (n = 1,574)")
    fig.tight_layout(); fig.savefig(a.out / "confusion_matrix_2025.png", dpi=170); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.5, 3.6)); names = list(cv)
    ax.bar(np.arange(len(names)) - .18, [cv[n]["pooled_A_macro_f1"] for n in names], .36, label="A: Week 3 baseline", color="#9aa5b1")
    ax.bar(np.arange(len(names)) + .18, [cv[n]["pooled_B_macro_f1"] for n in names], .36, label="B: selected SVM", color="#2b6cb0")
    ax.set_xticks(range(len(names)), ["random\n5-fold", "tail-grouped\n5-fold", "leave-one-\noperator-out", "2023 → 2024"])
    ax.set_ylabel("Pooled macro-F1"); ax.set_ylim(0.5, 1.0); ax.legend(fontsize=8); ax.set_title("Development cross-validation (2023–2024)")
    fig.tight_layout(); fig.savefig(a.out / "cross_validation.png", dpi=170); plt.close(fig)

    report = {"cross_validation": cv, "ab_2025": ab, "per_class_2025": per_class, "confusion_labels": labels,
              "confusion_matrix_2025": cm.tolist(), "top_confusions": [{"recorded": t, "predicted": p, "n": n} for (t, p), n in pairs],
              "failure_taxonomy": tax, "rules": rules, "rules_development": dev_stats, "rules_test_2025": test_stats,
              "rules_external_2025": ext_stats, "chosen_rule": chosen, "subgroups_2025": sub, "robustness_2025": robust,
              "runtime_seconds": round(time.time() - t0, 1)}
    (a.out / "week6_report.json").write_text(json.dumps(report, indent=2, default=str))
    (a.out / "chosen_rule.json").write_text(json.dumps(chosen_rule, indent=2))
    if a.update_config:                                    # deploy the development-chosen rule to the service config
        cfg.update({"refer_threshold_margin": chosen_rule["margin"], "boundary_margin": chosen_rule.get("boundary_margin"),
                    "boundary_classes": sorted(BOUNDARY), "max_oov_rate": 0.5, "refer_policy_version": f"week6-{chosen}",
                    "threshold_policy": ("chosen on development data only: margin threshold at 97% accepted accuracy on tail-grouped "
                                         "out-of-fold 2023-2024 margins, plus extra referral when the top two chapters are adjacent "
                                         "airframe chapters (27, 52, 53, 55, 57) and the margin is below boundary_margin; "
                                         "unknown-word guard refers narratives with >= 50% unknown words")})
        (a.model_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    if a.mlflow_uri:                                       # experiment tracking (optional)
        import mlflow
        mlflow.set_tracking_uri(a.mlflow_uri); mlflow.set_experiment("datavionics-week6")
        for name, res in cv.items():
            with mlflow.start_run(run_name=f"cv-{name}"):
                mlflow.log_params({"scheme": name, "model_A": "tfidf(1,2) min_df2 + logreg C1", "model_B": f"tfidf(1,1) + LinearSVC C{C_SEL}"})
                mlflow.log_metrics({k: v for k, v in res.items() if isinstance(v, float)})
        for r in rules:
            with mlflow.start_run(run_name=f"rule-{r['id']}"):
                mlflow.log_params({k: v for k, v in r.items()})
                mlflow.log_metrics({f"dev_{k}": v for k, v in dev_stats[r["id"]].items() if v is not None})
                mlflow.log_metrics({f"test2025_{k}": v for k, v in test_stats[r["id"]].items() if v is not None})
        with mlflow.start_run(run_name="error-analysis-2025"):
            mlflow.log_metrics({"accuracy": float(ok.mean()), "macro_f1": mf1(yte, pred, labels), "errors": int((~ok).sum())})
            for f_ in ("errors_2025.csv", "escaped_errors_2025.csv", "confusion_matrix_2025.png", "cross_validation.png", "week6_report.json"):
                mlflow.log_artifact(str(a.out / f_))
    print(f"done in {time.time() - t0:.1f}s -> {a.out}")


if __name__ == "__main__":
    main()
