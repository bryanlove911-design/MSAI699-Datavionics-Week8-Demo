---
title: Datavionics SDR Fault-Isolation Assistant
emoji: 🛠️
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Advisory ATA-chapter triage of maintenance narratives (FAA SDR)
---

Advisory-only API that suggests the reported two-digit ATA chapter of a maintenance discrepancy narrative,
or refers it to a technician when the model is uncertain. Not for fault diagnosis or return-to-service decisions.

Setup: Settings -> Variables and secrets -> add secret `DV_API_KEYS` (comma-separated keys) and variable `DV_MODE=assist` (demo only; Space storage is not persistent, so shadow records would be lost on restart).
Call: `curl -X POST https://<space>.hf.space/v1/classify -H "X-API-Key: <key>" -H "Content-Type: application/json" -d '{"narratives":["FOUND CRACK IN FUSELAGE SKIN AT STA 1240"]}'`
