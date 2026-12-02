import json
import pathlib
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
import xgboost as xgb
import yaml

ROOT = pathlib.Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "services" / "scoring"))
RULES_PATH = ROOT / "services" / "scoring" / "config" / "rules.yaml"

from app.features import FEATURE_SETS, compute_features  # noqa: E402
from app.models import Transaction  # noqa: E402
from app.rules import RuleEngine  # noqa: E402
from app.scoring import Scorer  # noqa: E402

T0 = datetime(2026, 10, 5, 12, 0, 0, tzinfo=timezone.utc)


def make_txn(txn_id="t1", type="TRANSFER", amount=500.0, old_org=10_000.0, account="C1", at=0, **kw):
    return Transaction(txn_id=txn_id, type=type, amount=amount, account_id=account, dest_id="C2",
                       old_balance_org=old_org, new_balance_org=max(old_org - amount, 0),
                       old_balance_dest=0, new_balance_dest=0,
                       timestamp=T0 + timedelta(seconds=at), **kw)


@pytest.fixture
def scorer():
    # rules only: results must not depend on whatever models happen to be in ./models
    return Scorer(RuleEngine.from_file(RULES_PATH))


@pytest.fixture
def model_dir(tmp_path):
    """A tiny model that learns: fraud <=> amount is >= 90% of the origin balance."""
    rng = np.random.default_rng(0)
    n = 3000
    old = rng.uniform(1_000, 100_000, n)
    ratio = np.where(rng.random(n) < 0.3, rng.uniform(0.9, 1.0, n), rng.uniform(0.0, 0.5, n))
    amount = old * ratio
    c = {"is_transfer": rng.random(n) < 0.5, "amount": amount, "hour": rng.integers(0, 24, n),
         "old_org": old, "new_org": np.maximum(old - amount, 0), "old_dest": np.zeros(n), "new_dest": amount}
    names = FEATURE_SETS["full"]
    clf = xgb.XGBClassifier(n_estimators=40, max_depth=3, random_state=0)
    clf.fit(compute_features(c, names), ratio >= 0.9)
    clf.save_model(str(tmp_path / "model.json"))
    (tmp_path / "meta.json").write_text(json.dumps(
        {"feature_set": "full", "features": names, "review_threshold": 0.5, "block_threshold": 0.9}))
    return tmp_path


def scorer_with(model_dir, tmp_path, **model_cfg):
    cfg = yaml.safe_load(RULES_PATH.read_text())
    cfg["model"] = {"enabled": True, "dir": str(model_dir), **model_cfg}
    p = tmp_path / "rules.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return Scorer.from_file(str(p))
