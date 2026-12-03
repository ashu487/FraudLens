import importlib
import sys

import yaml
from fastapi.testclient import TestClient

from app.adapters.storage import DuckDBStorage
from app.models import ScoreResult
from conftest import RULES_PATH, make_txn


def _flag(store, txn_id="t1"):
    """Store a blocked transaction, which also opens a case."""
    txn = make_txn(txn_id=txn_id, type="CASH_OUT", amount=5000, old_org=5000, is_fraud=True)
    result = ScoreResult(txn_id=txn_id, risk_score=0.9, decision="block", reasons=["account_drained"],
                         explanation={"decision": "block", "summary": "drained"})
    assert store.save_if_new(txn, result)


def test_label_closes_the_case(tmp_path):
    store = DuckDBStorage(str(tmp_path / "t.duckdb"))
    _flag(store)
    assert store.label_case("t1", "fraud", "emptied the account") == "ok"

    case = store.get_case("t1")
    assert case["status"] == "closed"
    assert case["analyst_label"] == "fraud"
    assert case["analyst_note"] == "emptied the account"
    assert case["reviewed_at"] is not None
    assert store.list_cases("open") == []


def test_unknown_case_is_not_found(tmp_path):
    store = DuckDBStorage(str(tmp_path / "t.duckdb"))
    assert store.label_case("nope", "legit", "") == "not_found"


def test_second_label_is_refused_and_original_kept(tmp_path):
    store = DuckDBStorage(str(tmp_path / "t.duckdb"))
    _flag(store)
    assert store.label_case("t1", "fraud", "first") == "ok"
    assert store.label_case("t1", "legit", "changed my mind") == "already_labeled"
    assert store.get_case("t1")["analyst_label"] == "fraud"


def test_label_endpoint_status_codes(tmp_path, monkeypatch):
    cfg = yaml.safe_load(RULES_PATH.read_text())
    cfg["model"]["enabled"] = False
    rules = tmp_path / "rules.yaml"
    rules.write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv("QUEUE_BACKEND", "local")
    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "api.duckdb"))
    monkeypatch.setenv("RULES_CONFIG", str(rules))
    for name in ("app.main", "app.config"):
        sys.modules.pop(name, None)
    main = importlib.import_module("app.main")

    txn = {"txn_id": "api1", "type": "CASH_OUT", "amount": 5000, "account_id": "C1", "dest_id": "C2",
           "old_balance_org": 5000, "new_balance_org": 0, "old_balance_dest": 0, "new_balance_dest": 0,
           "timestamp": "2026-10-05T12:00:00Z", "is_fraud": True}
    with TestClient(main.app) as c:
        assert c.post("/score", json=txn).json()["decision"] == "block"

        assert c.post("/cases/missing/label", json={"label": "fraud"}).status_code == 404
        assert c.post("/cases/api1/label", json={"label": "maybe"}).status_code == 422
        assert c.post("/cases/api1/label", json={"label": "fraud", "note": "x" * 501}).status_code == 422

        ok = c.post("/cases/api1/label", json={"label": "fraud", "note": "confirmed"})
        assert ok.status_code == 200
        assert ok.json()["status"] == "closed" and ok.json()["analyst_label"] == "fraud"

        assert c.post("/cases/api1/label", json={"label": "legit"}).status_code == 409
        assert c.get("/stats").json()["open_cases"] == 0
