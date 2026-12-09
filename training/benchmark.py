"""Latency / throughput benchmark against a running service, using real 2025 B747 narratives.

Usage: python training/benchmark.py --url http://127.0.0.1:8000 --key KEY --label "1 worker" --out results/benchmark.json
"""
from __future__ import annotations
import argparse, asyncio, csv, json, time
from pathlib import Path
import httpx, numpy as np


def narratives(data_dir: Path, n: int = 1574):
    with (data_dir / "SDR-2025-B747-extracted.csv").open(newline="", encoding="utf-8-sig") as f:
        return [r["Discrepancy"] for r in csv.DictReader(f) if r["Discrepancy"].strip()][:n]


async def run(url, key, texts, concurrency, batch, total_requests):
    lat, errors = [], 0
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(base_url=url, headers={"X-API-Key": key}, timeout=30,
                                 limits=httpx.Limits(max_connections=concurrency)) as c:
        async def one(i):
            nonlocal errors
            body = {"narratives": [texts[(i * batch + j) % len(texts)] for j in range(batch)]}
            async with sem:
                t = time.perf_counter(); r = await c.post("/v1/classify", json=body); lat.append((time.perf_counter() - t) * 1000)
                errors += r.status_code != 200
        await one(0)                                               # warm-up
        lat.clear(); t0 = time.perf_counter()
        await asyncio.gather(*(one(i) for i in range(total_requests)))
        wall = time.perf_counter() - t0
    a = np.array(lat)
    return {"concurrency": concurrency, "batch": batch, "requests": total_requests, "errors": errors,
            "p50_ms": round(float(np.percentile(a, 50)), 2), "p95_ms": round(float(np.percentile(a, 95)), 2),
            "p99_ms": round(float(np.percentile(a, 99)), 2),
            "requests_per_s": round(total_requests / wall, 1), "narratives_per_s": round(total_requests * batch / wall, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000"); ap.add_argument("--key", required=True)
    ap.add_argument("--data-dir", type=Path, default=Path("data")); ap.add_argument("--label", default="")
    ap.add_argument("--out", type=Path, default=Path("results/benchmark.json"))
    a = ap.parse_args(); texts = narratives(a.data_dir)
    rows = []
    for conc, batch, n in [(1, 1, 300), (8, 1, 1000), (32, 1, 2000), (8, 50, 200)]:
        r = asyncio.run(run(a.url, a.key, texts, conc, batch, n)); r["setup"] = a.label; rows.append(r); print(r)
    prev = json.loads(a.out.read_text()) if a.out.exists() else []
    a.out.write_text(json.dumps([p for p in prev if p.get("setup") != a.label] + rows, indent=2))


if __name__ == "__main__":
    main()
