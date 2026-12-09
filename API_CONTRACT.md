# Datavionics classification API - contract, versioning, and rollback (API 1.2)

## Integration pattern
Prototype: point-to-point. A work-order or technician interface (the trigger: user selects "Classify narrative")
calls this service directly over HTTPS and displays the result. Later stages place an API gateway in front
(per-customer keys, quotas, TLS) and an orchestration layer that may also call similar-case retrieval and
human-review routing. Orchestration follows defined rules; it is not by itself an autonomous agent.

## Endpoints (stable path /v1; a breaking change would be released as /v2 alongside /v1)
| Method | Path | Key | Purpose |
|---|---|---|---|
| GET | /health | no | readiness, api_version, model_version, mode, artifact hash, labels, startup time |
| GET | /v1/model-card | no | intended use, limits, metrics |
| POST | /v1/classify | yes | 1-50 narratives -> results (assist) or recorded only (shadow) |
| POST | /v1/feedback | yes | technician-reviewed chapter for (request_id, index) |

Request: `{"narratives": ["..."], "aircraft_family": "B747", "explain": true}`
Response: `request_id, api_version, model_version, mode, advisory, limitation, results[]`;
each result: `decision (SUGGEST | REFER_TO_TECHNICIAN), review_required (always true: human authorization is mandatory), suggested_ata_chapter, top_k[3], margin,
refer_reasons[], supporting_terms[], oov_rate`.

Scope and meaning of outputs
- Supported categories: ATA 25, 27, 32, 33, 52, 53, 55, 57; every other chapter is OTHER (frozen from Week 3 training data).
- Supported aircraft: B747, B767, A320. Any other `aircraft_family` is always referred to a technician.
- Narratives with no known maintenance vocabulary, or with a low decision margin, are referred.
- `score` and `margin` are uncalibrated linear-SVM decision values, not probabilities.
- `SUGGEST` means a higher-margin category suggestion, **not permission to act**; every prediction has `review_required=true`.
- `DV_LOG_HASH_KEY` optionally enables keyed-HMAC narrative fingerprints; without it, records contain no text fingerprint. Do not store raw narratives in logs.
- The API key is a demonstration access control, not enterprise authorization. A real pilot needs separate authenticated and authorized reviewers, feedback provenance checking, persistent rate limiting, TLS termination, and governed data retention.
- The experimental threshold was chosen on 2024 using the 2023-fit model and then applied to the refit 2023–2024 model: changes in decision margins make accepted-set metrics exploratory; recalibration and prospective grouped validation are required before use.
- `supporting_terms` are classification evidence (model reasoning), not a statement about aircraft condition. Every response also carries the header `X-Model-Version`.

## Failure behavior
| Condition | Response | Client action |
|---|---|---|
| missing/invalid key | 401 | fix configuration |
| invalid input (empty, >5,000 chars, >50 items, wrong field) | 422 | correct the request |
| too many requests | 429 | retry later; requests are read-only, so retries create no duplicate work |
| keys not configured | 503 | operations alert |
| internal error / service down | 500 / no connection | continue the standard manual workflow; nothing depends on the model |
| model artifact missing or altered | service refuses to start; /health fails | platform health check alerts administrator |

## Modes
`DV_MODE=shadow` (default): predictions recorded in records/predictions.jsonl, not returned. Technicians'
reviewed chapters arrive through /v1/feedback; training/shadow_report.py compares them.
`DV_MODE=assist`: suggestions returned as advisory output. Promotion from shadow to assist is a documented
human decision after the shadow review meets the acceptance criteria in deploy/DEPLOY.md.

## Model update and rollback
1. Retrain (training/week4_audited.py), export (training/week5_calibrate_export.py), and re-choose the referral rule on development data (training/week6_evaluation.py --update-config).
2. Run pytest and the shadow rehearsal; bump model_version; record changes below.
3. Deploy the new image under a new tag in shadow mode beside the current one; compare on the same traffic.
4. Promote by switching the gateway route; roll back by routing to the previous image tag. Records carry model_version, so results stay attributable.

## Change log
| API | Model | Change |
|---|---|---|
| 1.0 | wk4-E5-svm-C0.25 | initial: health, model card, classify |
| 1.1 | wk4-E5-svm-C0.25 | added aircraft-scope referral, uncalibrated-score notice, review_required, limitation, explain flag, shadow mode, /v1/feedback, X-Model-Version header |
| 1.3 | wk4-E5-svm-C0.25 | Week 6 referral rule R3 (adjacent-chapter rule) and unknown-word guard; /health and records report refer_policy; model weights unchanged |
| 1.2 | wk4-E5-svm-C0.25 | changed review_required to true for every prediction, optional HMAC-based fingerprint instead of unkeyed hash; model and reported accuracy unchanged |
