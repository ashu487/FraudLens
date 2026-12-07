import importlib
import json
import sys

import yaml
from fastapi.testclient import TestClient

from conftest import RULES_PATH


def _txn(txn_id):
    return {"txn_id": txn_id, "type": "CASH_OUT", "amount": 5000, "account_id": "C1", "dest_id": "C2",
            "old_balance_org": 5000, "new_balance_org": 0, "old_balance_dest": 0, "new_balance_dest": 0,
            "timestamp": "2026-10-05T12:00:00Z"}


def test_counters_reconcile_across_score_push_and_bad_data(tmp_path, monkeypatch):
    cfg = yaml.safe_load(RULES_PATH.read_text())
    cfg["model"]["enabled"] = False
    rules = tmp_path / "rules.yaml"
    rules.write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv("QUEUE_BACKEND", "push")
    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "c.duckdb"))
    monkeypatch.setenv("RULES_CONFIG", str(rules))
    for name in ("app.main", "app.config"):
        sys.modules.pop(name, None)
    main = importlib.import_module("app.main")

    with TestClient(main.app) as c:
        c.post("/score", json=_txn("a1"))                       # scored
        c.post("/score", json=_txn("a1"))                       # duplicate
        c.post("/score", json={"txn_id": "bad"})                # invalid body: refused with 422 before counting
        import base64
        env = {"message": {"data": base64.b64encode(json.dumps(_txn("a2")).encode()).decode()}}
        c.post("/pubsub/push", json=env)                        # scored via push
        c.post("/pubsub/push", json={"message": {"data": "!!"}})  # rejected: bad base64

        k = c.get("/stats").json()["counters"]
        assert k["received"] == k["scored"] + k.get("duplicates", 0) + k.get("rejected", 0)
        assert k["scored"] == 2 and k["duplicates"] == 1 and k["rejected"] == 1
