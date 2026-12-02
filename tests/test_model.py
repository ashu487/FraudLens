from conftest import make_txn, scorer_with
from app.model import FraudModel


def test_model_flags_near_drain_that_the_rules_miss(model_dir, tmp_path):
    s = scorer_with(model_dir, tmp_path)
    r = s.score(make_txn(amount=9_700.0, old_org=10_000.0))     # 97% of balance, not an exact drain
    assert "account_drained" not in r.reasons
    assert "model_block" in r.reasons and r.decision == "block"
    assert r.model_score > 0.9


def test_model_leaves_normal_txn_alone(model_dir, tmp_path):
    r = scorer_with(model_dir, tmp_path).score(make_txn(amount=100.0, old_org=10_000.0))
    assert r.decision == "approve" and r.model_score < 0.5


def test_out_of_scope_types_skip_the_model(model_dir, tmp_path):
    r = scorer_with(model_dir, tmp_path).score(make_txn(type="PAYMENT", amount=9_700.0, old_org=10_000.0))
    assert r.model_score is None and r.decision == "approve"


def test_thresholds_can_be_overridden_in_yaml(model_dir, tmp_path):
    s = scorer_with(model_dir, tmp_path, review_threshold=0.5, block_threshold=0.9999999)
    r = s.score(make_txn(amount=9_700.0, old_org=10_000.0))
    assert "model_review" in r.reasons and r.decision == "review"


def test_missing_model_folder_falls_back_to_rules_only(tmp_path):
    assert FraudModel.from_config({"enabled": True, "dir": str(tmp_path / "nope")}) is None
    assert FraudModel.from_config({"enabled": False, "dir": "x"}) is None
