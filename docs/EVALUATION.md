# Week 6 evaluation: testing, error analysis, and reliability

This page describes how the Datavionics classifier was tested in Week 6, what failed, and what changed.
All numbers come from `results/week6/week6_report.json`, produced by `training/week6_evaluation.py`.

## Evidence ledger

| Evidence | First reported | Week 6 status |
|---|---|---|
| 2025 accuracy 94.09%, macro-F1 0.8614 | Weeks 4–5 | Prior benchmark, rerun unchanged |
| 22 API tests | Week 5 | Regression suite, rerun |
| Exported model matches scikit-learn scores | Week 5 | Now an automated test, rerun |
| Cross-validation by tail, operator, and time | Week 6 | New |
| Strict operator holdout across all fleets | Week 6 | New |
| Paired comparison with McNemar's test | Week 6 | New (on the previously used 2025 set) |
| Failure taxonomy and escaped-error case file | Week 6 | New |
| Referral rule R3 and unknown-word guard | Week 6 | New, chosen on development data |
| Robustness to perturbed narratives | Week 6 | New |
| 17 reliability tests and 3 methodology audits | Week 6 | New |

## Data separation

- Development data: Boeing 747 reports from 2023–2024 (2,469), plus Boeing 767 and Airbus A320 reports used only for training.
- Test data: Boeing 747 reports from 2025 (1,574). This set was already used in Weeks 4 and 5, so 2025 results in this page are retrospective.
- All rule choices use development data only. The 2025 data is used once per rule, after the choice is fixed.

## Cross-validation

Ordinary random folds put reports from the same aircraft and operator on both sides of a split. Grouped and
time-ordered folds test harder questions: new aircraft, new operators, and the next year.

| Scheme | Baseline macro-F1 | Selected macro-F1 | Selected accuracy |
|---|---|---|---|
| Random stratified, 5 folds | 0.811 | 0.852 | 91.9% |
| Grouped by aircraft tail, 5 folds | 0.756 | 0.838 | 90.9% |
| Leave one operator out, 6 groups | 0.657 | 0.814 | 89.6% |
| Same, operator also removed from B767/A320 data (strict) | 0.657 | 0.814 | 89.2% |
| Train 2023, test 2024 | 0.608 | 0.770 | 86.5% |

The selected model beats the baseline in every fold. Random folds overstate performance; held-out operators
vary widely (fold macro-F1 0.640 to 0.873).

The first operator holdout still trained on the held-out operator's Boeing 767 and A320 reports. The strict run
(`training/week6_strict_operator_holdout.py`) removes those 2,130 reports as well. Pooled macro-F1 changed from
0.8138 to 0.8136, so that overlap did not inflate the result. Operators are matched by FAA operator designator.

## Paired comparison (offline A/B)

On the same 1,574 reports from 2025: both models correct 1,403; baseline only 18; selected only 78; both wrong 75.
McNemar's exact test gives p = 4.5 × 10⁻¹⁰. This is a retrospective paired comparison, not a randomized
operational A/B test, and it compares correctness rates, not macro-F1.

## Common failures

| Failure category | Errors | Missed by Week 5 referral |
|---|---|---|
| Airframe-related chapter ambiguity (27, 52, 53, 55, 57) | 38 | 7 |
| OTHER-class confusion | 23 | 0 |
| General or catch-all recorded code (for example, JASC 5100) | 17 | 9 |
| Other system confusion | 13 | 1 |
| Short narrative | 2 | 0 |

Six of the 17 missed errors are repeat reports of the same engineering order or service bulletin.
Case files: `results/week6/errors_2025.csv` and `results/week6/escaped_errors_2025.csv`. Reviewer notes in
those files are interpretations, not verified causes.

## Referral rules

| Rule | Development coverage | Development escaped errors | 2025 coverage | 2025 accuracy of suggestions | 2025 escaped errors |
|---|---|---|---|---|---|
| R0 Week 5 rule | 71.4% | 55 | 78.1% | 98.6% | 17 |
| R1 out-of-fold, 95% target | 87.0% | 107 | 88.8% | 97.6% | 33 |
| R2 out-of-fold, 97% target | 71.2% | 52 | 77.9% | 98.6% | 17 |
| R3 = R2 + airframe-chapter rule (chosen) | 67.2% | 44 | 74.9% | 98.8% | 14 |

R3's thresholds and selection used development data only, with a criterion fixed in advance: fewest development escaped errors with at least 65% coverage and
at least 97% accuracy of suggestions. On 2025 B767 and A320 reports, R3 reduced escaped errors from 53 to 50
and from 67 to 64.

These 2025 results are retrospective and exploratory, not independent validation: the 2025 set was examined in
Week 5, and the airframe-chapter idea came from inspecting those errors. A prospective test needs new data,
such as 2026 SDRs, scored with the frozen R3 policy.

## Robustness

| Change to each 2025 narrative | Predictions changed | Accuracy |
|---|---|---|
| Lowercase | 0.0% | 94.1% |
| Manual references removed | 0.3% | 94.0% |
| Typos in 10% of words | 1.7% | 93.3% |
| 20% of words dropped | 4.3% | 92.2% |
| First sentence only | 3.4% | 93.5% |

## Service regression

The benchmark (`results/week6/benchmark_week6.json`) completed 3,500 requests with no failures. With 8 concurrent
requests, the 95th-percentile latency was 28 ms on a 2-vCPU workspace.

## Limits

- Labels are operator-reported codes, not verified faults.
- Small operators (fewer than 30 reports) give unstable estimates.
- Benchmarks ran on a 2-vCPU cloud workspace, not the intended hangar computer.
- Effects on technicians (speed, trust, automation bias) need a separate human study.
