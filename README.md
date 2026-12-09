# Datavionics SDR knowledge service

This package contains the Datavionics advisory classifier for FAA Service Difficulty Report (SDR) narratives,
its FastAPI service, and the Week 6 testing, error-analysis, and reliability evaluation.

The service suggests the reported two-digit ATA chapter of a maintenance narrative. It doesn't diagnose
faults, determine airworthiness, or approve return to service. Every output requires review by an authorized
person (14 CFR Part 43).

## What's new in Week 6

- Cross-validation on development data: random, tail-grouped, leave-one-operator-out, and time-ordered.
- A paired offline comparison (A/B) of the Week 3 baseline and the selected model, with McNemar's test.
- Error analysis: a failure taxonomy for all 93 errors in 2025 and a case file for the 17 errors that the
  Week 5 referral rule missed.
- A new referral rule (R3), chosen on development data only, and an unknown-word guard. Its 2025 results are
  retrospective, because that set was examined before the rule was designed.
- A strict operator holdout that removes held-out operators from all aircraft families.
- 20 new tests (42 in total), MLflow run tracking, an executed Jupyter notebook, and a SHA-256 manifest.

For details, see [docs/EVALUATION.md](docs/EVALUATION.md).

## What's new in Week 7

- Similar-case retrieval, promised in the Week 1 proposal: `training/week7_retrieval.py` ranks 2023–2024 reports by
  similarity to each 2025 report and scores how often the retrieved cases share its recorded chapter.
- Report figures: `training/week7_make_figures.py` redraws all four figures of the final report from the saved results.

## What's new in Week 8

- Project demonstration: `demo/demo_server.py` runs the unchanged service in assist mode with a technician console at
  `/demo` (classification, referral reasons, evidence words, similar past cases, technician feedback). See
  [demo/README_DEMO.md](demo/README_DEMO.md). Recorded demo: Hong_MSAI699_WK8_Demo.mp4.

## Before you begin

You need Python 3.11 or later. Install the dependencies:

```bash
pip install -r requirements-dev.txt
```

## Reproduce the results

1. Export the model and run the Week 5 calibration:

   ```bash
   python training/week5_calibrate_export.py
   ```

2. Run the Week 6 evaluation, apply the chosen referral rule, and record the runs in MLflow:

   ```bash
   python training/week6_evaluation.py --update-config --mlflow-uri sqlite:///results/week6/mlflow.db
   ```

3. Run the strict operator holdout:

   ```bash
   python training/week6_strict_operator_holdout.py
   ```

4. Run the retrieval evaluation and redraw the report figures:

   ```bash
   python training/week7_retrieval.py
   python training/week7_make_figures.py
   ```

5. Run the test suite:

   ```bash
   python -m pytest -q tests
   ```

   The expected result is `42 passed`.

6. Optional: open the executed notebook `Week6_Evaluation.ipynb`, or view the MLflow runs:

   ```bash
   mlflow ui --backend-store-uri sqlite:///results/week6/mlflow.db
   ```

All random steps use seed 42, so repeated runs produce the same numbers. To check file integrity, run
`sha256sum -c MANIFEST.sha256`.

## Run the service

```bash
DV_MODE=assist DV_API_KEYS=demo uvicorn app.main:app --port 8000
curl -X POST localhost:8000/v1/classify -H "X-API-Key: demo" -H "Content-Type: application/json" \
     -d '{"narratives":["FOUND CRACK IN FUSELAGE SKIN AT STA 1240 STRINGER 14L"]}'
```

The API is described in [API_CONTRACT.md](API_CONTRACT.md). Safety rules and limits are in
[docs/SAFETY.md](docs/SAFETY.md) and [AUDIT_AND_LIMITATIONS.md](AUDIT_AND_LIMITATIONS.md).

## Package layout

| Path | Contents |
|---|---|
| `app/` | Inference engine (NumPy, no pickle) and FastAPI service |
| `model/` | Vocabulary, weights, `config.json` (thresholds and versions), model card |
| `training/` | Week 3–6 scripts; `week6_evaluation.py` produces all Week 6 results |
| `tests/` | `test_service.py` (22 Week 5 regression tests) and `test_week6_reliability.py` (17 reliability tests, 3 methodology audits) |
| `results/week6/` | Evaluation report (JSON), error case files (CSV), figures, MLflow store, benchmark |
| `docs/` | Evaluation and safety documentation |
| `data/`, `fleet_data/` | FAA SDR extracts used for training and evaluation |
