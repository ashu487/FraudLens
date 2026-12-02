import pytest
from conftest import RULES_PATH, make_txn
from app.adapters.storage import DuckDBStorage
from app.pipeline import Processor
from app.scoring import Scorer


def proc():
    return Processor(DuckDBStorage(":memory:"), Scorer.from_file(RULES_PATH, load_model=False))


def test_flagged_txn_opens_a_case_and_approved_does_not():
    p = proc()
    p.process(make_txn("ok", amount=100.0))
    p.process(make_txn("bad", amount=10_000.0, old_org=10_000.0, is_fraud=True))
    cases = p.storage.list_cases()
    assert [c["txn_id"] for c in cases] == ["bad"]
    assert cases[0]["status"] == "open" and cases[0]["decision"] == "block"
    assert p.storage.stats()["open_cases"] == 1 and p.counters["cases_opened"] == 1


def test_case_detail_has_parsed_explanation():
    p = proc()
    p.process(make_txn("bad", amount=10_000.0, old_org=10_000.0))
    case = p.storage.get_case("bad")
    assert case["explanation"]["rules"][0]["name"] == "account_drained"
    assert case["analyst_label"] is None and case["reviewed_at"] is None
    assert p.storage.get_case("missing") is None


def test_duplicate_does_not_open_a_second_case():
    p = proc()
    t = make_txn("bad", amount=10_000.0, old_org=10_000.0)
    p.process(t)
    assert p.process(t)[0] == "duplicate"
    assert len(p.storage.list_cases(status=None)) == 1


def test_result_and_case_are_saved_atomically():
    p = proc()
    p.storage.con.execute("DROP TABLE cases")        # force the case insert to fail
    with pytest.raises(Exception):
        p.process(make_txn("bad", amount=10_000.0, old_org=10_000.0))
    assert not p.storage.seen("bad")                 # result was rolled back, so a retry can succeed


def test_latency_summary():
    p = proc()
    assert p.latency_summary() == {"count": 0}
    for i in range(20):
        p.process(make_txn(f"l{i}", amount=100.0, account=f"C{i}"))
    s = p.latency_summary()
    assert s["count"] == 20 and 0 <= s["p50"] <= s["p95"] <= s["p99"] <= s["max"]
