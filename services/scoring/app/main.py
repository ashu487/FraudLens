import logging
from contextlib import asynccontextmanager
from typing import Literal
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from app.config import settings
from app.models import Transaction
from app.pipeline import Processor
from app.scoring import Scorer
from app.adapters.storage import get_storage

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    storage = get_storage(settings.storage_backend, path=settings.duckdb_path)
    scorer = Scorer.from_file(settings.rules_config)
    log.info("loaded rules: %s; model: %s", [r.name for r in scorer.engine.rules],
             scorer.model.meta.get("feature_set") if scorer.model else "none (rules-only)")
    processor = Processor(storage, scorer)
    app.state.storage, app.state.processor, app.state.scorer = storage, processor, scorer
    consumer = None
    if settings.queue_backend == "pubsub":
        from app.consumer import PubSubConsumer
        consumer = PubSubConsumer(settings.gcp_project, settings.pubsub_topic,
                                  settings.pubsub_subscription, processor.handle)
        consumer.start()
    yield
    if consumer:
        consumer.stop()


app = FastAPI(title="Fraud Scoring Service", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "env": settings.app_env,
            "model_loaded": request.app.state.scorer.model is not None,
            "counters": dict(request.app.state.processor.counters)}


@app.get("/rules")
def rules(request: Request):
    return request.app.state.scorer.describe()


@app.post("/score")
def score_txn(txn: Transaction, request: Request):
    status, result = request.app.state.processor.process(txn)
    if result is None:
        return {"status": status, "txn_id": txn.txn_id}
    return {"status": status, **result.model_dump()}


@app.get("/stats")
def stats(request: Request):
    p = request.app.state.processor
    return {"counters": dict(p.counters), "rule_hits": dict(p.rule_hits),
            "latency_ms": p.latency_summary(), **request.app.state.storage.stats()}


@app.get("/recent")
def recent(request: Request, n: int = 20):
    return request.app.state.storage.recent(min(n, 200))


@app.get("/cases")
def list_cases(request: Request, status: str = "open", limit: int = 50, usable: bool = False):
    """Flagged transactions waiting for an analyst. status=all returns every case.
    usable=true returns only cases that have a stored transaction (usable for retraining)."""
    return request.app.state.storage.list_cases(None if status == "all" else status,
                                                min(limit, 200), usable)


@app.get("/cases/{txn_id}")
def get_case(request: Request, txn_id: str):
    case = request.app.state.storage.get_case(txn_id)
    if case is None:
        raise HTTPException(status_code=404, detail="case not found")
    return case


class LabelIn(BaseModel):
    label: Literal["fraud", "legit"]
    note: str = Field(default="", max_length=500)


@app.post("/cases/{txn_id}/label")
def label_case(txn_id: str, body: LabelIn, request: Request):
    """Analyst verdict. Closes the case; a second label for the same case is refused (409)."""
    storage = request.app.state.storage
    outcome = storage.label_case(txn_id, body.label, body.note)
    if outcome == "not_found":
        raise HTTPException(status_code=404, detail="case not found")
    if outcome == "already_labeled":
        raise HTTPException(status_code=409, detail="case already labeled")
    return storage.get_case(txn_id)