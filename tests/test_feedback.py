from app.adapters.storage import DuckDBStorage
from app.models import ScoreResult
from conftest import make_txn


def test_labeled_cases_return_the_stored_transaction(tmp_path):
    store = DuckDBStorage(str(tmp_path / "f.duckdb"))
    txn = make_txn(txn_id="f1", type="TRANSFER", amount=800, old_org=800, is_fraud=True)
    result = ScoreResult(txn_id="f1", risk_score=0.9, decision="block", reasons=[],
                         explanation={"decision": "block", "summary": "x"})
    assert store.save_if_new(txn, result)

    assert store.labeled_cases() == []           # not labeled yet, so nothing to train on
    assert store.label_case("f1", "fraud", "") == "ok"

    [item] = store.labeled_cases()
    assert item["label"] == "fraud"
    assert item["txn"]["txn_id"] == "f1" and item["txn"]["amount"] == 800
    assert "payload" not in store.get_case("f1")  # internal column is not exposed by the API
