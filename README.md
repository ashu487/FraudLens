# Real-Time Fraud Detection Platform

Streaming fraud detection with explainable rules, a gradient-boosted model, a case queue for analysts,
and a feedback loop that retrains from analyst labels.

Built and measured locally with Docker Compose. The cloud adapters (Pub/Sub push, Firestore) are written
and tested against local emulators. Nothing has been deployed to a cloud provider.

## Results (local, laptop)

- **Model:** recall of 82.6% at a 1% false positive rate, on a time-based test split of the PaySim dataset.
  The model alone is used here. Rules plus model reach 100% recall at 0.34% false positives.
- **Throughput:** about 6,500 transactions per minute over HTTP, and about 3,100 per minute through the Pub/Sub push path.
- **Latency:** p95 of 87 ms over HTTP, and 183 ms through the push path, as measured by the client.
- **Feedback loop:** retraining on 112 simulated analyst labels did not improve the model. This is reported as a
  null result (see `docs/design.md`).

Full details, including limitations: [`docs/design.md`](docs/design.md). Model comparison: [`docs/model_results.md`](docs/model_results.md).

## Quick start (Windows PowerShell)
```powershell
copy .env.example .env
docker compose up --build
```
Then open:
- Scoring API: http://localhost:8080/health
- Analyst dashboard: http://localhost:8501

Stop with `docker compose down`. To reset results, run `docker compose down` first, then `Remove-Item data\fraud.duckdb*`.

## Tools
- `python scripts\train_model.py <csv>`: trains and compares the models
- `python scripts\evaluate_rules.py <csv>`: evaluates the rules on the full dataset
- `python scripts\simulate_analyst.py --limit 200`: labels cases using ground truth, for testing only
- `python scripts\retrain.py <csv>`: retrains with analyst labels and compares against the served model
- `python scripts\load_test.py --total 5000 --concurrency 8`: load test over HTTP (`--mode push` for the Pub/Sub path)
- `python -m pytest -q`: test suite

## Structure
- `services/scoring`: FastAPI scoring service (rules, model, explanations, case queue, storage adapters)
- `services/dashboard`: Streamlit analyst console, which calls the scoring API
- `services/simulator`: transaction generator (PaySim replay, fraud bursts, duplicates, bad messages)
- `scripts/`: training, evaluation, retraining, load testing
- `docs/`: design doc, model results, retraining and load-test reports
- `tests/`: unit and integration tests
- `infra/terraform`: out of scope (no cloud deployment)

## Roadmap
- [x] Week 1: scaffold, data exploration
- [x] Week 2: simulator and ingestion
- [x] Week 3: rules engine
- [x] Week 4: ML model
- [x] Week 5: explanations, case queue, latency metrics
- [x] Week 6: analyst labeling, dashboard, feedback loop
- [x] Week 7 (local): Pub/Sub push endpoint, Firestore storage (tested against the emulator), load test. Cloud deployment, Terraform and CI/CD are out of scope, by choice (cost)