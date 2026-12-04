# Design Doc (draft)

## Goal
Real-time fraud detection platform: stream transactions, score with rules + ML,
explain decisions, give analysts a dashboard and a feedback loop.

## Success metrics
- Recall >= __% at false positive rate <= __%
- p95 scoring latency <= __ ms
- Sustained throughput >= __ txn/min

## Architecture
Simulator -> Pub/Sub -> Scoring service (rules + model) -> Storage (BigQuery / DuckDB)
-> Dashboard. Cloud pieces sit behind adapters so local and GCP share one codebase.

## Decisions & tradeoffs
(Add as you go. Interviewers love this section.)
Rules v2 on full PaySim: precision 100%, recall 97.8%, false positive rate 0%; 179 fraud cases missed (154 TRANSFER, 25 CASH_OUT, 25 with origin balance 0)

week 3 result: {"counters":{"received":1287,"scored":1247,"duplicates":29,"rejected":11},"rule_hits":{"account_drained":54,"large_risky_amount":258,"velocity_burst":24},"by_decision":{"review":24,"approve":1169,"block":54},"confusion":{"tp":78,"fp":0,"fn":24,"tn":1145},"precision":1.0,"recall":0.7647,"false_positive_rate":0.0}

## Feedback loop (Week 6)

**What was built:** analysts label cases Fraud or Legit (once per case; the case leaves the
queue). The retraining script adds those labels to the PaySim training data and compares the
new model with the served one on a time slice the labels never touch.

**Result:** <paste the comparison table from docs/retrain_20261204-100733.md>

**Decision:** keep `models/no_origin`. The retrained model was no better, so it was not promoted.

**Interpretation:** with about 100 labels against ~1.67M training rows (3,193 fraud), the
labels add roughly 3% more fraud examples at best, so no measurable change is expected.
This shows the loop works end to end, not that feedback cannot help.

**Caveats:** labels are simulated (state if from ground truth), not real analysts; the label
weight must be chosen on validation, never on the test slice.

**What would change the answer:** more labels, label weight tuned on validation, a confidence
interval on the metric difference, and labeling the cases the model is least sure about.

## Retrained model 
Analyst-labeled cases usable for training: 112  (skipped: {'no_transaction_stored': 221, 'other_type': 0, 'no_step': 0, 'validation_period': 13, 'test_period': 75})

Test period (PaySim, never used for training or labels)
| Model | PR-AUC | Recall @ FPR 0.1% | Recall @ FPR 1% | Precision (review) | Recall (review) | FPR (review) |
|---|---|---|---|---|---|---|
| served: no_origin (no labels) | 0.8142 | 75.97% | 82.57% | 65.00% | 80.04% | 0.335% |
| retrained with 112 labeled cases | 0.8134 | 75.97% | 82.50% | 65.05% | 79.87% | 0.333% |