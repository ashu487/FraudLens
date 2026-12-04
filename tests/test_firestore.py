import os
import uuid

import pytest

firestore_storage = pytest.importorskip("app.adapters.firestore_storage")
from app.models import ScoreResult  # noqa: E402
from conftest import make_txn  # noqa: E402

pytestmark = pytest.mark.skipif(
    not os.getenv("FIRESTORE_EMULATOR_HOST"),
    reason="needs the Firestore emulator: set FIRESTORE_EMULATOR_HOST (for example localhost:8081)")


def _store():
    # a fresh project id per test, so tests never see each other's data
    return firestore_storage.FirestoreStorage(f"test-{uuid.uuid4().hex[:8]}")


def _flag(store, txn_id, risk=0.9, is_fraud=True):
    txn = make_txn(txn_id=txn_id, type="CASH_OUT", amount=5000, old_org=5000, is_fraud=is_fraud)
    result = ScoreResult(txn_id=txn_id, risk_score=risk, decision="block", reasons=["account_drained"],
                         explanation={"decision": "block", "summary": f"drained {txn_id}"})
    assert store.save_if_new(txn, result) is True


def test_duplicate_is_not_stored_twice():
    store = _store()
    _flag(store, "d1")
    assert store.seen("d1")
    txn = make_txn(txn_id="d1", type="CASH_OUT", amount=5000, old_org=5000)
    result = ScoreResult(txn_id="d1", risk_score=0.0, decision="approve")
    assert store.save_if_new(txn, result) is False


def test_flag_label_and_stats_follow_the_same_rules_as_duckdb():
    store = _store()
    _flag(store, "l1")
    assert store.stats()["open_cases"] == 1
    assert store.labeled_cases() == []

    assert store.label_case("l1", "fraud", "emptied the account") == "ok"
    assert store.label_case("l1", "legit", "changed my mind") == "already_labeled"
    assert store.label_case("nope", "legit", "") == "not_found"

    stats = store.stats()
    assert stats["open_cases"] == 0
    assert stats["confusion"]["tp"] == 1 and stats["precision"] == 1.0

    case = store.get_case("l1")
    assert case["status"] == "closed" and case["analyst_label"] == "fraud"
    assert case["has_transaction"] is True
    assert "payload" not in case

    [item] = store.labeled_cases()
    assert item["label"] == "fraud" and item["txn"]["txn_id"] == "l1"


def test_open_cases_come_back_riskiest_first():
    store = _store()
    _flag(store, "low", risk=0.6)
    _flag(store, "high", risk=0.95)
    ids = [c["txn_id"] for c in store.list_cases("open")]
    assert ids == ["high", "low"]
