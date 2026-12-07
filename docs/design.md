# Design Doc

## Goal
Real-time fraud detection: stream transactions, score them with explainable rules plus an
ML model, let analysts review and label flagged cases, and retrain from their labels.

All measurements below come from a local Docker setup on a laptop, unless stated otherwise.
Nothing in this project has been deployed to a cloud provider.

## Success metrics: targets and measured results

| Metric | Target | Measured | Source |
|---|---|---|---|
| Recall at FPR of 1% or less | at least 80% | 82.6% (model alone, `no_origin`, PaySim test period) | `docs/model_results.md` |
| p95 scoring latency | under 200 ms | 87 ms (HTTP, client-side); 183 ms (Pub/Sub push, client-side) | `docs/load_test_results.md` |
| Sustained throughput | at least 1,000 txn/min | 6,547 txn/min (HTTP); 3,139 txn/min (push) | `docs/load_test_results.md` |

The latency and throughput numbers are local. They say nothing about cloud behaviour.

## Architecture (as built)

```
Simulator (PaySim replay, bursts, duplicates, bad messages)
   |  Pub/Sub emulator (pull)   or   POST /pubsub/push (push, for Cloud Run)   or   POST /score
   v
Scoring service (FastAPI)
   validate -> dedupe (txn_id) -> velocity windows -> rules -> model -> explain -> store
   |
   +-- DuckDB (local)        or   Firestore (tested against the emulator only)
   v
Analyst dashboard (Streamlit, calls the scoring API over HTTP)
   label Fraud / Legit  ->  labeled cases  ->  scripts/retrain.py  ->  new model version
```

BigQuery analytics is not implemented.

## Decisions and tradeoffs

- **Rules plus ML, scored additively.** Rules are transparent and carry most of the detection. The model adds
  what the rules miss, and neither overrides the other. Each contributes to the score and to the explanation.
- **Local-first with swappable adapters.** Storage is behind an interface, with DuckDB locally and Firestore as a
  GCP option. The same code runs in both. Keeping the cloud out of the critical path also avoided paying for a
  trial before the code worked.
- **Time-based split, thresholds at a fixed FPR on validation.** A random split would leak future information.
  Thresholds are set by how many false alarms are allowed, not by probability values, because
  `scale_pos_weight` makes the probabilities uncalibrated.
- **Three feature sets.** `full` includes origin-account balances, which leak PaySim's fraud label: it reaches
  a PR-AUC of 1.0, which is not a real result. `base` (no balances) is the honest floor. `no_origin` is served,
  because the `account_drained` rule already covers the origin-balance signal.
- **Shared feature code.** One feature module serves both training and scoring, with a test that checks batch
  and single-row results match. This prevents training/serving skew.
- **The `>=` bug.** The first version of the drained-account rule used `amount >= old_balance`. That caused about
  80% false positives in the live stream (precision 21.7%). The fix uses exact matching within 0.01, and a
  regression test covers it.
- **Duplicates are checked before scoring, and the result and case are saved in one transaction.** This is
  correct under at-least-once delivery, and a test proves that a failed save rolls back cleanly.
- **Event-time velocity windows.** Windows use the transaction's own timestamp, so replays and tests are
  deterministic.
- **Push endpoint: bad data is acknowledged, infrastructure errors are retried.** Retrying malformed data
  cannot succeed, so it is rejected and acknowledged. Server errors return 500, so Pub/Sub retries.
- **Analyst queue: highest risk first, then oldest first within each risk level.** This keeps the queue
  stable while new cases arrive.
- **Feedback loop.** Each case stores the full transaction, so a label can become a training row. Retraining
  uses the PaySim training period plus labeled cases, weighted up. It is evaluated only on the PaySim test
  period, and labels are never used for evaluation. New versions are saved separately; nothing is promoted
  automatically.

## Results

### Rules on the full PaySim dataset
Precision 100%, recall 97.82%, false positive rate 0%. 179 fraud cases were missed: 154 TRANSFER and 25 CASH_OUT.
Only 25 of the missed cases had origin balance 0. The other ~154 had a non-zero balance without an exact drain.
These have not been investigated yet.

### Model comparison (PaySim test period)

| Features | Model | PR-AUC | Recall at FPR 0.1% | Recall at FPR 1% |
|---|---|---|---|---|
| base | XGBoost | 0.4090 | 31.33% | 47.09% |
| no_origin | XGBoost | 0.8142 | 75.97% | 82.57% |
| full | XGBoost | 1.0000 | 100.00% | 100.00% (leaked, not a real result) |
| no_origin | Isolation Forest | 0.0428 | 0.05% | 8.69% |

Isolation Forest does poorly because fraud in PaySim looks like ordinary large transfers, not outliers.

### Rules versus rules plus model (test period)

| Combination | Precision | Recall | FPR | Missed fraud recovered | New false positives |
|---|---|---|---|---|---|
| rules only | 100.00% | 97.53% | 0.000% | - | - |
| rules + base | 72.76% | 98.50% | 0.286% | 41 of 105 | 1,570 |
| rules + no_origin | 69.88% | 100.00% | 0.335% | 105 of 105 | 1,835 |

The served configuration is rules plus `no_origin`, with the model's block weight set to 0.6. A model flag alone
therefore goes to review, not block.

### Feedback loop
112 labeled cases, weighted 5x, were added to the PaySim training data, and the model was retrained on that.
On the PaySim test period, PR-AUC went from 0.8142 to 0.8134, and recall at 0.1% FPR stayed at 75.97%.
This was a null result: the model did not improve.
Full report: `docs/retrain_20261204-100733.md`.
The labels were simulated, and 188 of the 200 were fraud, so they say little about false positives.

### Load test (laptop, Docker, Python client on the same machine)

| Path | Transactions | Throughput | p95 (client) | p95 (server) |
|---|---|---|---|---|
| HTTP `/score`, 8 workers | 5,000 | 6,547 per min | 87 ms | 55 ms |
| Pub/Sub push, 8 workers | 2,000 | 3,139 per min | 183 ms | 111 ms |
| Pub/Sub push, 1 worker | 500 | 1,029 per min | 64 ms | 60 ms |

The Python client shares the laptop's CPU, so these are lower bounds, not ceilings. The server's latency window
covers the last 5,000 messages and so can include earlier runs; the client numbers are the clean ones.

## Limitations
- **PaySim is synthetic.** Origin balances leak the label. Time of day is partly a generator artifact.
  Destination-balance features are also partly artifacts, so even `no_origin` is optimistic.
- **Threshold drift.** Thresholds set at 0.1% FPR on validation gave 0.29% to 0.38% on the test period.
  Fraud prevalence also shifts between splits (0.14% in validation, 0.77% in test), so precision is not comparable
  across splits. Quote recall and FPR.
- **Budget-based thresholds** flag a fixed share of legitimate traffic, even for a perfect model.
  A precision-based threshold would be better, and it is not implemented.
- **Feedback loop is untested with real analysts.** Labels came from a simulated analyst, and nearly all were
  fraud, because the queue only contains flagged cases. The model cannot learn much about false positives from
  these labels.
- **The 179 missed fraud cases are unexplained.** Partial drains are the likely cause, but this is unverified.
- **Velocity state lives in memory,** per process. Several instances would each see only part of an account's
  activity.
- **Live recall is lower than offline recall,** by design: the simulator's bursts mean only the velocity rules
  can catch some of them, and the rules only score from the fifth transaction onward.
- **Hour-of-day fallback.** Serving uses the PaySim `step` when a transaction has one, and otherwise uses the
  timestamp's hour. Real traffic without a `step` may therefore differ from training.
- **Latency numbers are from a laptop.** Cloud behaviour has not been measured.
- **Firestore has only been tested against the local emulator.** Pub/Sub push has only been tested locally.

## Status
- Done: Weeks 1 to 6 (pipeline, rules, model, explanations, case queue, analyst labeling, dashboard, feedback loop).
- Done locally: Pub/Sub push endpoint, Firestore storage (tested against the emulator), load test.
- Out of scope, by choice (cost): BigQuery sink, Terraform, cloud deployment, Workload Identity Federation CI/CD,
  cloud monitoring, dead-letter topic, cloud load test. The Pub/Sub push endpoint and Firestore storage are written
  for GCP and tested locally, but not deployed.
- Remaining: demo video, blog post, resume bullets.