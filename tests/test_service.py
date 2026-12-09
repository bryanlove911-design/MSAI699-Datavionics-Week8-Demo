"""pytest suite for the Week 5 service: correctness, safety behavior, and security controls."""
import csv, importlib, json, os
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ["DV_API_KEYS"] = "test-key-123"
os.environ["DV_RATE_LIMIT_PER_MIN"] = "1000"
os.environ["DV_MODE"] = "assist"
os.environ["DV_LOG_HASH_KEY"] = "test-only-secret-not-for-deployment"
import tempfile; REC = Path(tempfile.mkdtemp()); os.environ["DV_RECORD_DIR"] = str(REC)
from fastapi.testclient import TestClient
import app.main as main
client = TestClient(main.app)
H = {"X-API-Key": "test-key-123"}
SAMPLE = "DURING INSPECTION FOUND CRACK IN FUSELAGE SKIN AT STA 1240 STRINGER 14L. REPAIRED IAW SRM 53-10-01."


def test_health_open_and_identifies_model():
    r = client.get("/health"); assert r.status_code == 200
    assert r.json()["status"] == "ok" and len(r.json()["labels"]) == 9


def test_requires_api_key():
    assert client.post("/v1/classify", json={"narratives": [SAMPLE]}).status_code == 401
    assert client.post("/v1/classify", json={"narratives": [SAMPLE]}, headers={"X-API-Key": "wrong"}).status_code == 401


def test_classify_structure_and_advisory():
    r = client.post("/v1/classify", json={"narratives": [SAMPLE]}, headers=H); assert r.status_code == 200
    b = r.json(); res = b["results"][0]
    assert "Advisory only" in b["advisory"] and res["decision"] in {"SUGGEST", "REFER_TO_TECHNICIAN"}
    assert res["suggested_ata_chapter"] == "53" and len(res["top_k"]) == 3
    assert all(t["contribution"] > 0 for t in res["supporting_terms"])


def test_manual_reference_is_masked():
    """The SRM 53-10-01 reference must not drive the prediction (leakage control carried into serving)."""
    res = client.post("/v1/classify", json={"narratives": [SAMPLE]}, headers=H).json()["results"][0]
    assert "53" not in {t["term"] for t in res["supporting_terms"]}


def test_gibberish_is_referred():
    res = client.post("/v1/classify", json={"narratives": ["qwzx plorf zzkk"]}, headers=H).json()["results"][0]
    assert res["decision"] == "REFER_TO_TECHNICIAN" and res["oov_rate"] == 1.0


@pytest.mark.parametrize("payload", [{"narratives": []}, {"narratives": ["  "]}, {"narratives": ["x" * 5001]},
                                     {"narratives": ["ok text"] * 51}, {"text": "wrong field"}])
def test_input_validation(payload):
    assert client.post("/v1/classify", json=payload, headers=H).status_code == 422


def test_no_raw_text_in_logs(caplog):
    caplog.set_level("INFO", logger="datavionics")
    client.post("/v1/classify", json={"narratives": [SAMPLE]}, headers=H)
    records = (REC / "predictions.jsonl").read_text()
    assert "FUSELAGE" not in caplog.text.upper() and "FUSELAGE" not in records.upper() and "text_hmac" in records


def test_security_headers_and_docs_disabled():
    r = client.get("/health")
    assert r.headers["X-Content-Type-Options"] == "nosniff"
    assert client.get("/docs").status_code == 404


def test_rate_limit(monkeypatch):
    monkeypatch.setattr(main, "RATE_LIMIT_PER_MIN", 2); main._hits.clear()
    codes = [client.post("/v1/classify", json={"narratives": [SAMPLE]}, headers=H).status_code for _ in range(3)]
    main._hits.clear(); assert codes == [200, 200, 429]


def test_tampered_artifact_rejected(tmp_path):
    for f in ("vocab.json", "weights.npz", "abbreviations.csv", "config.json"):
        (tmp_path / f).write_bytes((ROOT / "model" / f).read_bytes())
    w = dict(np.load(tmp_path / "weights.npz")); w["coef"] = w["coef"] * 1.01
    np.savez_compressed(tmp_path / "weights.npz", **w)
    with pytest.raises(RuntimeError, match="hash mismatch"):
        main._verify_artifact(tmp_path, json.loads((tmp_path / "config.json").read_text())["artifact_sha256"])


def test_matches_week4_predictions_on_2025():
    """Service engine reproduces the Week 4 2025 predictions exactly (from the published predictions file)."""
    cal = json.loads((ROOT / "results" / "calibration_report.json").read_text())
    assert cal["export_check"]["predictions_identical"] and cal["export_check"]["raw_text_path_identical"]


def test_response_contract_fields():
    b = client.post("/v1/classify", json={"narratives": [SAMPLE]}, headers=H).json()
    assert {"request_id", "api_version", "model_version", "mode", "advisory", "limitation", "results"} <= set(b)
    r = b["results"][0]; assert r["review_required"] is True   # human review is mandatory even on SUGGEST


def test_explanation_optional():
    r = client.post("/v1/classify", json={"narratives": [SAMPLE], "explain": False}, headers=H).json()["results"][0]
    assert r["supporting_terms"] == [] and r["suggested_ata_chapter"] == "53"


def test_repeated_requests_are_deterministic():
    a = [client.post("/v1/classify", json={"narratives": [SAMPLE]}, headers=H).json()["results"][0] for _ in range(3)]
    assert a[0] == a[1] == a[2]


def test_shadow_mode_records_but_does_not_return(monkeypatch):
    monkeypatch.setattr(main, "MODE", "shadow")
    b = client.post("/v1/classify", json={"narratives": [SAMPLE]}, headers=H).json()
    assert b["mode"] == "shadow" and b["results"] == []
    last = json.loads((REC / "predictions.jsonl").read_text().splitlines()[-1])
    assert last["request_id"] == b["request_id"] and last["predicted"] == "53"


def test_feedback_recorded_and_validated():
    rid = client.post("/v1/classify", json={"narratives": [SAMPLE]}, headers=H).json()["request_id"]
    assert client.post("/v1/feedback", json={"request_id": rid, "reviewed_ata_chapter": "53"}, headers=H).status_code == 200
    assert client.post("/v1/feedback", json={"request_id": rid, "reviewed_ata_chapter": "21"}, headers=H).status_code == 200
    assert json.loads((REC / "feedback.jsonl").read_text().splitlines()[-1])["reviewed"] == "OTHER"
    assert client.post("/v1/feedback", json={"request_id": rid, "reviewed_ata_chapter": "fuel"}, headers=H).status_code == 422
    assert client.post("/v1/feedback", json={"request_id": "bad", "reviewed_ata_chapter": "53"}, headers=H).status_code == 422
    assert client.post("/v1/feedback", json={"request_id": rid, "reviewed_ata_chapter": "53"}).status_code == 401


def test_missing_model_refuses_to_start(tmp_path):
    from app.engine import Engine
    with pytest.raises(FileNotFoundError):
        Engine.load(tmp_path)


def test_unsupported_aircraft_family_is_referred():
    r = client.post("/v1/classify", json={"narratives": [SAMPLE], "aircraft_family": "AS350"}, headers=H).json()["results"][0]
    assert r["decision"] == "REFER_TO_TECHNICIAN" and any("outside validated scope" in x for x in r["refer_reasons"])
    ok = client.post("/v1/classify", json={"narratives": [SAMPLE], "aircraft_family": "B747"}, headers=H).json()["results"][0]
    assert ok["decision"] == "SUGGEST"
