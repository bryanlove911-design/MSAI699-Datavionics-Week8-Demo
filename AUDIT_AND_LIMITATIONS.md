# Package audit and limitations

- A rerun reproduced the saved model on the 1,574 Boeing 747 (2025) test records: accuracy 0.9409148666, macro-F1 0.8613962343. These are retrospective *reported-category* metrics, not physical fault-diagnosis accuracy.
- The HTTP benchmark was recorded on one worker with 2 vCPUs. Treat those timings as local demonstration measurements, not guaranteed deployment performance.
- API safety: `review_required` now remains true on every returned suggestion (high margin is NOT authorization), while `REFER_TO_TECHNICIAN` marks extra escalation.
- Privacy: optional `DV_LOG_HASH_KEY` creates an HMAC text fingerprint; without a key the fingerprint is null. This avoids weak unsalted truncated SHA-256 text fingerprints. Logs still require access controls and retention policy.
- The runtime Dockerfile uses JSON/NPZ and does NOT ship or execute `selected_model.pkl`. The pickle is included in this research ZIP solely for controlled reproducibility; load it only when its provenance is trusted.
- Prototype API-key authentication, in-process rate limiting, and the feedback endpoint do not establish enterprise role-based authorization or reviewer identity. Deploy behind TLS with enterprise authentication/authorization; independently validate reviewed labels and audit feedback provenance.
- The category referral threshold was selected on a 2023-fit model's 2024 data and applied to a final 2023–2024 fitted model. Margins may shift after refitting. The observed 2025 accepted-set accuracy (98.62% on 78.08% of reports) is a *retrospective exploratory* figure, not a calibrated guarantee. Redo threshold selection on independent/grouped data before deployment.
- In-class shadow rehearsal used historical SDR labels, not a real MRO pilot or verified technician review. No cloud service/container build, real-world operational test, labor saving or safety improvement was confirmed here.

## Week 6 update

- The threshold-transfer concern above is addressed: thresholds are now chosen on tail-grouped out-of-fold margins from models trained like the deployed one. The re-derived 97% threshold (0.926) is close to the Week 5 value (0.918).
- The deployed rule is R3 (see docs/EVALUATION.md). On 2025 it suggests 74.9% of reports at 98.8% agreement with the recorded category; 14 errors are not referred (17 under the Week 5 rule).
- 2025 results remain retrospective because that set was used in Weeks 4 and 5, and the R3 idea came from inspecting its errors. R3 is a candidate safeguard until tested prospectively on new data.
- Strict operator holdout: removing held-out operators' B767/A320 reports (2,130) changed pooled macro-F1 from 0.8138 to 0.8136.
- `selected_model.pkl` needs scikit-learn 1.9.1 (pinned in requirements-dev.txt); other versions warn when loading it. The service does not load it.
