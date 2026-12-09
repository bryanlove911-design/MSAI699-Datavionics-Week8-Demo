# Week 8 demonstration: Datavionics technician console

The demo runs the deployed Week 5-7 service (`app/main.py`, unchanged, API 1.3, model wk4-E5-svm-C0.25, referral policy week6-R3)
in assist mode, with a one-page technician console and a demo-only similar-case endpoint (the Week 7 retrieval method).

## Run it
```bash
pip install -r requirements.txt
DV_MODE=assist DV_API_KEYS=demo-key python -m uvicorn demo.demo_server:app --port 8000
# open http://localhost:8000/demo
```
The console sends the key `demo-key`; it is a demonstration credential only (see API_CONTRACT.md for production requirements).

## What the console shows for one write-up
- decision: SUGGEST or REFER_TO_TECHNICIAN, with the referral reasons (low margin, airframe-chapter ambiguity, unknown words, aircraft family outside B747/B767/A320)
- suggested ATA chapter, top 3 chapter scores (uncalibrated SVM decision values) and evidence words (exact per-word contributions)
- five most similar past cases from 2,469 Boeing 747 development reports (2023-2024), cosine similarity in the service's TF-IDF space;
  no 2025 report is in the index
- technician review: the recorded chapter is sent to `/v1/feedback` (records/feedback.jsonl)

## Demo cases (real 2025 FAA SDR Boeing 747 reports, held out from training)
| Case | Result shown |
|---|---|
| Tire burst | SUGGEST ATA 32, margin 2.06; all 5 similar cases ATA 32 |
| Tire burst, aircraft family B737 | REFER: outside validated aircraft scope |
| Flap drive caution | REFER: airframe chapter ambiguity (27 vs 52, margin 1.035 < 1.076); top answer ATA 27 is correct |
| Spoiler damage | REFER: low decision margin (0.764 < 0.926) |
| Nose cargo door bird strike | SUGGEST ATA 53 (margin 1.45) but the operator coded ATA 52: one of the 14 errors that escape R3 on 2025; the technician records 52 |

`/demo` and `/demo/similar` are demonstration additions; the production API (`/health`, `/v1/model-card`, `/v1/classify`, `/v1/feedback`) is unchanged.
