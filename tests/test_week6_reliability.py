"""Week 6 tests: reliability rule, robustness to input variation, failure behavior, and reproducibility.

These tests are new in Week 6. The 22 tests in test_service.py are the Week 5 regression suite.
"""
import csv, json, os, pickle, sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("DV_API_KEYS", "test-key-123")
os.environ.setdefault("DV_MODE", "assist")
from fastapi.testclient import TestClient  # noqa: E402
import app.main as main                     # noqa: E402
from app.engine import Engine, normalize_text  # noqa: E402

client = TestClient(main.app)
H = {"X-API-Key": "test-key-123"}
ENGINE = Engine.load(ROOT / "model")
CFG = json.loads((ROOT / "model" / "config.json").read_text())
SAMPLE = "DURING INSPECTION FOUND CRACK IN FUSELAGE SKIN AT STA 1240 STRINGER 14L. REPAIRED IAW SRM 53-10-01."


def _test_2025():
    sys.path.insert(0, str(ROOT / "training"))
    import week4_audited as w4
    _, test, labels, *_ = w4.load_747(ROOT / "data")
    return test


@pytest.fixture(scope="module")
def test2025():
    return _test_2025()


# ---- reproducibility -------------------------------------------------------------------------------
def test_engine_scores_match_sklearn_pipeline_case_by_case(test2025):
    """Exported NumPy model reproduces every 2025 score of the original scikit-learn pipeline."""
    model = pickle.load(open(ROOT / "model" / "selected_model.pkl", "rb"))
    X = [r["x"] for r in test2025]
    diff = np.abs(model.decision_function(X) - ENGINE.scores_normalized(X))
    assert diff.max() < 1e-9


def test_service_referrals_match_evaluated_rule(test2025):
    """The deployed referral decisions equal the R3 decisions evaluated in week6_evaluation.py."""
    rep = json.loads((ROOT / "results" / "week6" / "week6_report.json").read_text())
    expected = rep["rules_test_2025"][rep["chosen_rule"]]
    out = [ENGINE.predict(r["raw_text"], explain=False) for r in test2025]
    y = np.array([r["target"] for r in test2025])
    pred = np.array([o["suggested_ata_chapter"] for o in out]); sug = np.array([o["decision"] == "SUGGEST" for o in out])
    assert int(sug.sum()) == expected["suggested"]
    assert int(((pred != y) & sug).sum()) == expected["errors_not_referred"]


# ---- reliability rule ---------------------------------------------------------------------------------
def test_boundary_rule_refers_adjacent_chapter_ambiguity(test2025):
    """Every 2025 report whose top two chapters are airframe-related chapters and whose margin lies between the
    base threshold and the boundary threshold is referred with the adjacent-chapter reason; others are not."""
    bset, thr, bthr = set(CFG["boundary_classes"]), CFG["refer_threshold_margin"], CFG["boundary_margin"]
    hits = 0
    for r in test2025:
        out = ENGINE.predict(r["raw_text"], explain=False)
        top2 = {t["ata_chapter"] for t in out["top_k"][:2]}
        in_band = top2 <= bset and thr <= out["margin"] < bthr
        flagged = any("airframe chapter ambiguity" in x for x in out["refer_reasons"])
        assert flagged == in_band
        hits += in_band
    assert hits > 0


def test_unknown_word_guard_refers_mostly_unknown_text():
    out = ENGINE.predict("crack qwzx plorf zzkk vrrnt blorp")
    assert out["decision"] == "REFER_TO_TECHNICIAN" and any("unknown words" in r for r in out["refer_reasons"])


# ---- robustness to input variation -------------------------------------------------------------------
@pytest.mark.parametrize("variant", [
    SAMPLE.lower(),
    "   " + SAMPLE.replace(" ", "   ") + "\n\t",
    "<p>" + SAMPLE + "</p>",
    SAMPLE.replace("IAW SRM 53-10-01", "IAW SRM 53-10-02"),
])
def test_prediction_invariant_to_formatting(variant):
    assert ENGINE.predict(variant)["suggested_ata_chapter"] == ENGINE.predict(SAMPLE)["suggested_ata_chapter"]


def test_batch_equals_single_and_order_invariant():
    texts = [SAMPLE, "LH AILERON PCU LEAKING HYDRAULIC FLUID. REPLACED PCU.", "CABIN ODOR REPORTED BY CREW"]
    single = [client.post("/v1/classify", json={"narratives": [t]}, headers=H).json()["results"][0] for t in texts]
    batch = client.post("/v1/classify", json={"narratives": texts}, headers=H).json()["results"]
    rev = client.post("/v1/classify", json={"narratives": texts[::-1]}, headers=H).json()["results"][::-1]
    assert single == batch == rev


@pytest.mark.parametrize("text", ["ÄÖÜ crack 🛠️ in skin", "1234 5678 9999", "-----", "a"])
def test_unusual_text_never_crashes_and_is_handled(text):
    r = client.post("/v1/classify", json={"narratives": [text]}, headers=H)
    assert r.status_code == 200 and r.json()["results"][0]["decision"] in {"SUGGEST", "REFER_TO_TECHNICIAN"}


# ---- failure behavior --------------------------------------------------------------------------------
def test_malformed_json_is_rejected():
    r = client.post("/v1/classify", content=b"{not json", headers={**H, "Content-Type": "application/json"})
    assert r.status_code == 422


def test_size_boundary_exact():
    assert client.post("/v1/classify", json={"narratives": ["x" * 5000]}, headers=H).status_code == 200
    assert client.post("/v1/classify", json={"narratives": ["x" * 5001]}, headers=H).status_code == 422


def test_missing_abbreviation_file_prevents_start(tmp_path):
    for f in ("vocab.json", "weights.npz", "config.json"):
        (tmp_path / f).write_bytes((ROOT / "model" / f).read_bytes())
    with pytest.raises(FileNotFoundError):
        Engine.load(tmp_path)


def test_health_reports_referral_policy():
    assert client.get("/health").json()["refer_policy"] == CFG["refer_policy_version"]


# ---- methodology audits -------------------------------------------------------------------------------
W6 = ROOT / "results" / "week6"


def test_strict_operator_holdout_consistent_and_strict():
    """The lenient run reproduces the Week 6 operator holdout, and the strict run really removed auxiliary
    (B767/A320) reports of held-out operators."""
    strict = json.loads((W6 / "strict_operator_holdout.json").read_text())
    rep = json.loads((W6 / "week6_report.json").read_text())
    assert abs(strict["pooled_lenient_macro_f1"] - rep["cross_validation"]["leave_one_operator_out"]["pooled_B_macro_f1"]) < 1e-9
    assert sum(f["auxiliary_removed"] for f in strict["folds"]) > 0


def test_deployed_rule_is_the_development_choice():
    chosen = json.loads((W6 / "chosen_rule.json").read_text())
    rep = json.loads((W6 / "week6_report.json").read_text())
    assert rep["chosen_rule"] == chosen["id"] == CFG["refer_policy_version"].split("-")[-1]
    assert CFG["refer_threshold_margin"] == chosen["margin"] and CFG["boundary_margin"] == chosen["boundary_margin"]


def test_week5_rule_taken_from_week5_record():
    rep = json.loads((W6 / "week6_report.json").read_text())
    w5 = json.loads((ROOT / "results" / "calibration_report.json").read_text())
    r0 = next(r for r in rep["rules"] if r["id"] == "R0")
    assert r0["margin"] == w5["threshold"]
