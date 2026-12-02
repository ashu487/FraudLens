import json
import math

from conftest import make_txn, scorer_with


def test_approved_txn_has_no_explanation(scorer):
    assert scorer.score(make_txn()).explanation is None


def test_drained_account_explanation(scorer):
    ex = scorer.score(make_txn(amount=10_000.0, old_org=10_000.0)).explanation
    assert ex["decision"] == "block" and ex["summary"].startswith("BLOCK")
    assert ex["rules"][0]["name"] == "account_drained"
    assert "10,000.00" in ex["rules"][0]["why"] and "empty" in ex["rules"][0]["why"]
    assert ex["model"] is None                      # fixture scorer is rules-only
    json.dumps(ex)                                  # must be JSON-serialisable


def test_velocity_explanation_mentions_the_count(scorer):
    for i in range(4):
        scorer.score(make_txn(f"v{i}", amount=100.0, at=i))
    ex = scorer.score(make_txn("v4", amount=100.0, at=4)).explanation
    assert ex["decision"] == "review"
    assert "5 transactions" in ex["rules"][0]["why"] and "60 seconds" in ex["rules"][0]["why"]


def test_shap_contributions_add_up_to_the_score(model_dir, tmp_path):
    s = scorer_with(model_dir, tmp_path)
    r = s.score(make_txn(amount=9_700.0, old_org=10_000.0))      # near-drain, rules miss it
    m = r.explanation["model"]
    assert m["units"] == "log-odds" and m["top_features"]
    # SHAP additivity: sigmoid(base + sum of contributions) must equal the model's own score
    assert abs(1 / (1 + math.exp(-m["margin"])) - r.model_score) < 1e-3
    shap = [abs(f["shap"]) for f in m["top_features"]]
    assert shap == sorted(shap, reverse=True)
    assert any(x["name"].startswith("model_") for x in r.explanation["rules"])
    json.dumps(r.explanation)


def test_rule_flag_still_shows_model_view(model_dir, tmp_path):
    s = scorer_with(model_dir, tmp_path)
    ex = s.score(make_txn(amount=10_000.0, old_org=10_000.0)).explanation
    assert ex["model"] is not None and ex["model"]["score"] > 0.5
