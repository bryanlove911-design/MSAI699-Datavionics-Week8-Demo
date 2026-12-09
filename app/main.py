"""Datavionics SDR fault-isolation assistant: FastAPI service (advisory only).

Endpoints (contract in API_CONTRACT.md; the /v1 path stays stable across model versions)
  GET  /health            readiness + model identity (no key required)
  GET  /v1/model-card     intended use, limits, metrics (no key required)
  POST /v1/classify       1-50 narratives -> suggested ATA chapter, top-3, refer decision, optional evidence terms
  POST /v1/feedback       technician-reviewed chapter for an earlier prediction (reference for shadow evaluation)

Modes (DV_MODE)
  shadow  (default)  predictions are recorded for later comparison with reviewed categories but NOT returned,
                     so they cannot direct work; the existing human workflow continues unchanged
  assist             predictions are returned to the technician as advisory suggestions

Initialization vs request handling: the model, category mapping, version, and artifact hash are loaded and
verified once at startup (the service refuses to start if anything is missing or altered); each request only
validates input and applies the frozen pipeline. Nothing is refitted per request.

Security controls: API key (constant-time compare), request size/count limits, per-key rate limit, no raw
narrative text in logs or record files (SHA-256 prefix only), pickle-free model loading with hash check,
security headers, interactive docs disabled unless DV_ENABLE_DOCS=1.
"""
from __future__ import annotations
import hashlib, hmac, json, logging, os, threading, time, uuid
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from app.engine import Engine

T_START = time.perf_counter()
MODEL_DIR = Path(os.getenv("DV_MODEL_DIR", Path(__file__).resolve().parents[1] / "model"))
API_KEYS = {k.strip() for k in os.getenv("DV_API_KEYS", "").split(",") if k.strip()}
MODE = os.getenv("DV_MODE", "shadow").lower()
RECORD_DIR = Path(os.getenv("DV_RECORD_DIR", "records"))
RATE_LIMIT_PER_MIN = int(os.getenv("DV_RATE_LIMIT_PER_MIN", "600"))
MAX_TEXT_CHARS, MAX_BATCH = 5000, 50
API_VERSION = "1.3"
ADVISORY = ("Advisory only. Suggests the reported ATA chapter of a maintenance narrative to direct troubleshooting; "
            "it does not diagnose a fault, determine airworthiness, or approve return to service. The certificated "
            "mechanic remains responsible under 14 CFR Part 43 and must use current manufacturer data.")
LIMITATION = ("Reported-system classification, not a root-cause diagnosis. Scores are uncalibrated SVM decision values, "
              "not probabilities; evidence terms describe the model's reasoning, not the aircraft's condition.")
SUPPORTED_FAMILIES = {"B747", "B767", "A320"}       # aircraft families represented in training and holdout evaluation

log = logging.getLogger("datavionics")
logging.basicConfig(level=logging.INFO, format="%(message)s")
if MODE not in {"shadow", "assist"}:
    raise RuntimeError(f"DV_MODE must be 'shadow' or 'assist', got {MODE!r}")


def _verify_artifact(model_dir: Path, expected: str) -> None:
    sha = hashlib.sha256((model_dir / "weights.npz").read_bytes() + (model_dir / "vocab.json").read_bytes()).hexdigest()
    if expected and sha != expected:
        raise RuntimeError(f"model artifact hash mismatch: {sha} != {expected}")


# ---------------------------------------------------------------- initialization (once, at startup)
ENGINE = Engine.load(MODEL_DIR)                      # raises if any artifact is missing -> service does not start
_verify_artifact(MODEL_DIR, ENGINE.config.get("artifact_sha256", ""))
MODEL_VERSION = ENGINE.config.get("model_version", "dev")
REFER_POLICY = ENGINE.config.get("refer_policy_version", "week5-R0")
LABELS = [str(c) for c in ENGINE.classes]
RECORD_DIR.mkdir(parents=True, exist_ok=True)
_lock = threading.Lock()
STARTUP_MS = round((time.perf_counter() - T_START) * 1000, 1)
log.info(json.dumps({"event": "startup", "model_version": MODEL_VERSION, "mode": MODE, "startup_ms": STARTUP_MS}))

app = FastAPI(title="Datavionics SDR Fault-Isolation Assistant", version=API_VERSION,
              docs_url="/docs" if os.getenv("DV_ENABLE_DOCS") == "1" else None, redoc_url=None,
              openapi_url="/openapi.json" if os.getenv("DV_ENABLE_DOCS") == "1" else None)


def _record(name: str, row: dict) -> None:
    """Append one JSON line (never narrative text) to records/<name>.jsonl."""
    with _lock, (RECORD_DIR / f"{name}.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")


# ---------------------------------------------------------------- schemas
class ClassifyRequest(BaseModel):
    narratives: List[str] = Field(..., min_length=1, max_length=MAX_BATCH,
                                  description="Free-text discrepancy narratives (SDR 'Discrepancy' style)")
    aircraft_family: str | None = Field(None, max_length=20, description="Optional, e.g. B747; logged for drift monitoring")
    explain: bool = Field(True, description="Return evidence terms (adds about 20% to model compute time)")

    @field_validator("narratives")
    @classmethod
    def _check(cls, v):
        for t in v:
            if not t or not t.strip(): raise ValueError("narrative must not be empty")
            if len(t) > MAX_TEXT_CHARS: raise ValueError(f"narrative longer than {MAX_TEXT_CHARS} characters")
        return v


class TermOut(BaseModel):
    term: str; contribution: float

class ChapterScore(BaseModel):
    ata_chapter: str; score: float

class Result(BaseModel):
    decision: Literal["SUGGEST", "REFER_TO_TECHNICIAN"]; review_required: bool
    suggested_ata_chapter: str; top_k: List[ChapterScore]; margin: float
    refer_reasons: List[str]; supporting_terms: List[TermOut]; oov_rate: float

class ClassifyResponse(BaseModel):
    request_id: str; api_version: str; model_version: str; mode: Literal["shadow", "assist"]
    advisory: str; limitation: str; results: List[Result]

class FeedbackRequest(BaseModel):
    request_id: str = Field(..., min_length=12, max_length=12, pattern=r"^[0-9a-f]{12}$")
    index: int = Field(0, ge=0, lt=MAX_BATCH)
    reviewed_ata_chapter: str = Field(..., description="Two-digit chapter recorded after technician review, or OTHER")

    @field_validator("reviewed_ata_chapter")
    @classmethod
    def _chapter(cls, v):
        v = v.strip().upper()
        if v not in LABELS and not (len(v) == 2 and v.isdigit()):
            raise ValueError("reviewed_ata_chapter must be a two-digit chapter or OTHER")
        return v if v in LABELS else "OTHER"     # chapters outside the nine classes map to OTHER, as in training


# ---------------------------------------------------------------- security
_hits: dict[str, deque] = defaultdict(deque)

def require_key(x_api_key: str | None = Header(default=None)) -> str:
    if not API_KEYS:
        raise HTTPException(503, "service not configured: set DV_API_KEYS")
    if not x_api_key or not any(hmac.compare_digest(x_api_key, k) for k in API_KEYS):
        raise HTTPException(401, "invalid or missing API key")
    key_id = hashlib.sha256(x_api_key.encode()).hexdigest()[:8]
    q, now = _hits[key_id], time.monotonic()
    while q and now - q[0] > 60: q.popleft()
    if len(q) >= RATE_LIMIT_PER_MIN: raise HTTPException(429, "rate limit exceeded")
    q.append(now)
    return key_id


@app.middleware("http")
async def headers_and_size(request: Request, call_next):
    cl = request.headers.get("content-length")
    if cl and cl.isdigit() and int(cl) > MAX_BATCH * MAX_TEXT_CHARS * 2:
        return JSONResponse({"detail": "request too large"}, status_code=413)
    try:
        resp = await call_next(request)
    except Exception:                                  # never leak internals; the client falls back to the manual workflow
        log.exception(json.dumps({"event": "error", "path": request.url.path}))
        resp = JSONResponse({"detail": "classification unavailable; continue the standard manual workflow"}, status_code=500)
    resp.headers.update({"X-Content-Type-Options": "nosniff", "Cache-Control": "no-store",
                         "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer", "X-Model-Version": MODEL_VERSION})
    return resp


# ---------------------------------------------------------------- routes
@app.get("/health")
def health():
    return {"status": "ok", "api_version": API_VERSION, "model_version": MODEL_VERSION, "refer_policy": REFER_POLICY, "mode": MODE,
            "artifact_sha256": ENGINE.config.get("artifact_sha256", "")[:12], "labels": LABELS, "startup_ms": STARTUP_MS}


@app.get("/v1/model-card")
def model_card():
    p = MODEL_DIR / "model_card.json"
    return json.loads(p.read_text()) if p.exists() else {"advisory": ADVISORY}


@app.post("/v1/classify", response_model=ClassifyResponse)
def classify(req: ClassifyRequest, key_id: str = Depends(require_key)):
    rid, t0 = uuid.uuid4().hex[:12], time.perf_counter()
    results = [ENGINE.predict(t, explain=req.explain) for t in req.narratives]
    fam = (req.aircraft_family or "").strip().upper().replace("-", "")
    if fam and fam not in SUPPORTED_FAMILIES:            # outside validated scope -> always route to a technician
        for r in results:
            r["refer_reasons"].append(f"aircraft family {req.aircraft_family!r} outside validated scope (B747, B767, A320)")
            r["decision"], r["review_required"] = "REFER_TO_TECHNICIAN", True
    ms = (time.perf_counter() - t0) * 1000
    # An unhashed (or unsalted SHA-256) narrative fingerprint can be guessed by dictionary attacks.
    # Store a keyed HMAC only if the operator supplies a secret; otherwise store no text fingerprint.
    log_hash_key = os.getenv("DV_LOG_HASH_KEY", "")
    hashes = [hmac.new(log_hash_key.encode(), t.encode(), hashlib.sha256).hexdigest()[:16]
              if log_hash_key else None for t in req.narratives]
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for i, (h, r) in enumerate(zip(hashes, results)):  # prediction record for shadow/pilot evaluation (no text)
        _record("predictions", {"ts": now, "request_id": rid, "index": i, "text_hmac": h, "mode": MODE,
                                "model_version": MODEL_VERSION, "refer_policy": REFER_POLICY, "family": req.aircraft_family,
                                "predicted": r["suggested_ata_chapter"], "decision": r["decision"],
                                "margin": r["margin"], "oov_rate": r["oov_rate"]})
    log.info(json.dumps({"event": "classify", "request_id": rid, "key": key_id, "n": len(results), "ms": round(ms, 2),
                         "mode": MODE, "model_version": MODEL_VERSION, "decisions": [r["decision"] for r in results]}))
    return {"request_id": rid, "api_version": API_VERSION, "model_version": MODEL_VERSION, "mode": MODE,
            "advisory": ADVISORY, "limitation": LIMITATION,
            "results": [] if MODE == "shadow" else results}   # shadow: recorded, never shown


@app.post("/v1/feedback")
def feedback(req: FeedbackRequest, key_id: str = Depends(require_key)):
    _record("feedback", {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "request_id": req.request_id,
                         "index": req.index, "reviewed": req.reviewed_ata_chapter, "key": key_id})
    return {"status": "recorded"}
