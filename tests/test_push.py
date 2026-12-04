import base64
import importlib
import json
import sys

import yaml
from fastapi.testclient import TestClient

from conftest import RULES_PATH


def _envelope(payload: bytes, message_id="m1") -> dict:
    return {"message": {"data": base64.b64encode(payload).decode(), "messageId": message_id,
                        "publishTime": "2026-10-05T12:00:00Z", "attributes": {}},
            "subscription": "projects/fraud-local/subscriptions/transactions-scoring"}


def _txn_bytes(txn_id="p1") -> bytes:
    txn = {"txn_id": txn_id, "type": "CASH_OUT", "amount": 5000, "account_id": "C1", "dest_id": "C2",
           "old_balance_org": 5000, "new_balance_org": 0, "old_balance_dest": 0, "new_balance_dest": 0,
           "timestamp": "2026-10-05T12:00:00Z", "is_fraud": True}
    return json.dumps(txn).encode()


def _app(tmp_path, monkeypatch):
    cfg = yaml.safe_load(RULES_PATH.read_text())
    cfg["model"]["enabled"] = False
    rules = tmp_path / "rules.yaml"
    rules.write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv("QUEUE_BACKEND", "push")          # no pull consumer, as on Cloud Run
    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "push.duckdb"))
    monkeypatch.setenv("RULES_CONFIG", str(rules))
    for name in ("app.main", "app.config"):
        sys.modules.pop(name, None)
    return importlib.import_module("app.main")


def test_push_scores_once_and_acks_duplicates(tmp_path, monkeypatch):
    main = _app(tmp_path, monkeypatch)
    with TestClient(main.app) as c:
        r = c.post("/pubsub/push", json=_envelope(_txn_bytes("p1")))
        assert r.status_code == 200 and r.json()["status"] == "scored"

        again = c.post("/pubsub/push", json=_envelope(_txn_bytes("p1"), message_id="m2"))
        assert again.status_code == 200 and again.json()["status"] == "duplicate"


def test_push_acks_bad_data_so_it_is_not_retried_forever(tmp_path, monkeypatch):
    main = _app(tmp_path, monkeypatch)
    with TestClient(main.app) as c:
        bad_json = c.post("/pubsub/push", json=_envelope(b'{"txn_id": "x"}'))
        assert bad_json.status_code == 200 and bad_json.json()["status"] == "rejected"

        bad_b64 = c.post("/pubsub/push", json={"message": {"data": "!!not base64!!"}})
        assert bad_b64.status_code == 200 and bad_b64.json()["reason"] == "invalid base64"

        stats = c.get("/stats").json()
        assert stats["counters"]["rejected"] == 2


def test_infrastructure_failure_returns_500_so_pubsub_retries(tmp_path, monkeypatch):
    main = _app(tmp_path, monkeypatch)
    with TestClient(main.app, raise_server_exceptions=False) as c:
        def broken(raw):
            raise RuntimeError("database unavailable")
        c.app.state.processor.handle = broken
        r = c.post("/pubsub/push", json=_envelope(_txn_bytes("p9")))
        assert r.status_code == 500
