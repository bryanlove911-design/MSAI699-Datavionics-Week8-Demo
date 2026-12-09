# Deployment options (same container image everywhere)

Strategy: demonstration on Hugging Face (public FAA data only); pilot at one MRO on an edge/hangar computer by default
(proprietary narratives stay on site, no GPU or internet needed); move to a managed cloud service when several sites
need central updates and monitoring under a data agreement.

Build and run locally:
    docker build -t datavionics-sdr:wk5 .
    docker run -p 7860:7860 -e DV_API_KEYS=change-me -e DV_MODE=assist -v $PWD/records:/srv/records datavionics-sdr:wk5
    curl localhost:7860/health

1. Hugging Face Spaces (demo / class showcase)
   - Create a Docker Space; copy deploy/HF_SPACE_README.md to README.md at the repo root with Dockerfile, app/, model/, requirements.txt.
   - Add DV_API_KEYS as a Space secret. Free CPU tier is sufficient (service uses ~75 MB RAM).
   - Use only public FAA SDR-derived artifacts; never send operator-proprietary narratives to a public Space.

2. Small MRO production pilot: managed container service (scale to zero)
   - AWS App Runner or ECS Fargate (image in ECR; key in Secrets Manager), Google Cloud Run (key in Secret Manager),
     or Azure Container Apps (key in Key Vault). 0.25-0.5 vCPU / 512 MB, min instances 0-1, HTTPS by default.
   - Put an API gateway in front for per-customer keys and quotas; ship JSON logs (no narrative text) to CloudWatch / Cloud Logging / Log Analytics.

3. Offline / hangar edge (no internet, export-controlled or proprietary data)
   - Same image on a hangar laptop or mini-PC; the model is 1.8 MB and needs no GPU.

Pilot sequence at one MRO (proposed; not yet performed)
   1. Shadow (DV_MODE=shadow): the existing human workflow is unchanged; predictions are recorded only.
      Technicians' reviewed chapters are submitted to /v1/feedback; training/shadow_report.py scores agreement.
      Recording predictions alone proves nothing: only predictions with a reviewed reference are scored.
   2. Acceptance review by qualified maintenance personnel: agreement on suggested reports, referral rates by
      chapter and aircraft, and any misleading suggestion on safety-critical chapters (e.g., ATA 27).
   3. Assist (DV_MODE=assist) only after that documented decision; keep monitoring referral and OOV rates.

Model update procedure (details in API_CONTRACT.md): retrain with training/week4_audited.py, re-run training/week5_calibrate_export.py
(threshold re-chosen on the newest validation year), run pytest, bump model_version, redeploy; config.json carries
the artifact SHA-256 that the service verifies at startup.
