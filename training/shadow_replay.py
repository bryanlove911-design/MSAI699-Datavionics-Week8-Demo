"""Offline rehearsal of the shadow workflow (simulation, not a live pilot).

Sends every cleaned 2025 Boeing 747 narrative to a running service in shadow mode, then submits the
FAA-recorded JASC chapter through /v1/feedback as a stand-in for the technician-reviewed category.
shadow_report.py then scores the recorded predictions. Because the stand-in reference is the same label
used in Week 4, the result must reproduce the Week 4 2025 figures; this checks the integration path
(request -> record -> feedback -> comparison), not new model accuracy.

Usage: python training/shadow_replay.py --url http://127.0.0.1:8000 --key KEY
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import httpx
sys.path.insert(0, str(Path(__file__).resolve().parent))
import week4_audited as w4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000"); ap.add_argument("--key", required=True)
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    a = ap.parse_args()
    _, test, *_ = w4.load_747(a.data_dir)
    with httpx.Client(base_url=a.url, headers={"X-API-Key": a.key}, timeout=30) as c:
        assert c.get("/health").json()["mode"] == "shadow", "start the service with DV_MODE=shadow"
        for i in range(0, len(test), 50):
            chunk = test[i:i + 50]
            r = c.post("/v1/classify", json={"narratives": [x["raw_text"] for x in chunk], "aircraft_family": "B747"}).json()
            assert r["results"] == [], "shadow mode must not return predictions"
            for j, x in enumerate(chunk):
                c.post("/v1/feedback", json={"request_id": r["request_id"], "index": j, "reviewed_ata_chapter": x["target"]}).raise_for_status()
    print(f"replayed {len(test)} narratives with reviewed references")


if __name__ == "__main__":
    main()
