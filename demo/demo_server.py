"""MSAI 699 Week 8 | Datavionics demonstration server.

Runs the deployed Week 5-7 service (app.main, unchanged) in assist mode and adds, for demonstration only:
  GET  /demo          technician console (single HTML page) that calls the real /v1/classify and /v1/feedback
  POST /demo/similar  similar-case retrieval (Week 7 method): cosine similarity in the service's own TF-IDF space,
                      index = 2,469 Boeing 747 development reports (2023-2024); 2025 reports are never in the index.

Usage (from the package root):
  DV_MODE=assist DV_API_KEYS=demo-key python -m uvicorn demo.demo_server:app --port 8000
  then open http://localhost:8000/demo
"""
from __future__ import annotations
import html, os, re, sys
from pathlib import Path
import numpy as np
from fastapi import Depends
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "training"))
from app.main import app, ENGINE, require_key            # noqa: E402  (the deployed service, unchanged)
import week6_evaluation as w6                             # noqa: E402

train, _test, _labels, _abbr, _extra, _hold = w6.load(ROOT / "data", ROOT / "fleet_data")
_rows, _vecs = [], []
for r in train:
    idx, val = ENGINE._vector(r["x"])
    if len(idx):
        v = np.zeros(len(ENGINE.idf)); v[idx] = val
        _vecs.append(v.astype(np.float32)); _rows.append(r)
INDEX = np.vstack(_vecs)                                   # rows are l2-normalized -> dot product = cosine similarity


def _clean(t: str) -> str:
    t = html.unescape(re.sub(r"<[^>]+>", " ", t)); t = re.sub(r"\s+", " ", t).strip()
    return t if len(t) <= 220 else t[:217] + "..."


class SimilarRequest(BaseModel):
    narrative: str = Field(..., min_length=1, max_length=5000)
    k: int = Field(5, ge=1, le=10)


@app.post("/demo/similar")
def similar(req: SimilarRequest, key_id: str = Depends(require_key)):
    from app.engine import normalize_text
    idx, val = ENGINE._vector(normalize_text(req.narrative, ENGINE.abbr))
    if not len(idx):
        return {"index_size": len(_rows), "cases": []}
    sims = INDEX[:, idx] @ val
    top = np.argsort(-sims)[: req.k]
    return {"index_size": len(_rows), "index": "Boeing 747 SDR development reports, 2023-2024",
            "cases": [{"year": _rows[i]["year"], "reported_ata_chapter": _rows[i]["target"], "operator": _rows[i]["operator"],
                       "similarity": round(float(sims[i]), 3), "narrative": _clean(_rows[i]["raw_text"])} for i in top]}


@app.get("/demo", response_class=HTMLResponse)
def console():
    return (Path(__file__).parent / "console.html").read_text(encoding="utf-8")


from fastapi.responses import FileResponse   # noqa: E402

@app.get("/demo/fonts/{name}")
def font(name: str):
    if name not in {"inter.woff2", "sg.woff2"}:
        from fastapi import HTTPException
        raise HTTPException(404)
    return FileResponse(Path(__file__).parent / "fonts" / name, media_type="font/woff2")
