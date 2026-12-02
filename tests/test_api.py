import importlib
import sys

import yaml
from fastapi.testclient import TestClient
from conftest import RULES_PATH


def test_score_cases_and_stats_endpoints(tmp_path, monkeypatch):
    cfg = yaml.safe_load(RULES_PATH.read_text())
    cfg["model"]["enabled"] = False                  # never depend on locally trained models
    rules = tmp_path / "rules.yaml"
    rules.write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv("QUEUE_BACKEND", "local")
    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "t.duckdb"))
    monkeypatch.setenv("RULES_CONFIG", str(rules))
    for name in ("app.main", "app.config"):          # settings are read at import time
        sys.modules.pop(name, None)
    main = importlib.import_module("app.main")

    txn = {"txn_id": "api1", "type": "CASH_OUT", "amount": 5000, "account_id": "C1", "dest_id": "C2",
           "old_balance_org": 5000, "new_balance_org": 0, "old_balance_dest": 0, "new_balance_dest": 0,
           "timestamp": "2026-10-05T12:00:00Z", "is_fraud": True}
    with TestClient(main.app) as c:
        r = c.post("/score", json=txn).json()
        assert r["decision"] == "block" and r["explanation"]["rules"][0]["name"] == "account_drained"
        assert c.post("/score", json=txn).json()["status"] == "duplicate"

        listed = c.get("/cases").json()
        assert len(listed) == 1 and listed[0]["txn_id"] == "api1"
        detail = c.get("/cases/api1").json()
        assert detail["explanation"]["decision"] == "block"
        assert c.get("/cases/nope").status_code == 404
        assert c.get("/cases?status=closed").json() == []

        stats = c.get("/stats").json()
        assert stats["open_cases"] == 1 and stats["latency_ms"]["count"] == 1
        assert c.get("/health").json()["model_loaded"] is False
