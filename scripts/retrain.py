"""Feedback loop: retrain the fraud model with analyst-labeled cases, then compare old vs new.

Training data
  * the PaySim training period (same time split as train_model.py), and
  * analyst-labeled cases whose step falls in that training period, weighted up by --label-weight.
Evaluation
  * the PaySim TEST period only. Analyst labels are never used to evaluate, and cases from the
    validation or test period are never trained on, so the comparison stays honest.

Stop the stack first (docker compose down): DuckDB allows one writer at a time, and this script
opens the database file directly.

Writes models/retrained-<timestamp>/{model.json, meta.json} and docs/retrain_<timestamp>.md.
It does NOT change rules.yaml. You promote a version by editing model.dir yourself.
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "scoring"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.adapters.storage import DuckDBStorage  # noqa: E402
from app.features import FEATURE_SETS, compute_features  # noqa: E402
import train_model as tm  # noqa: E402  (reuses the same loader, split helpers and metrics)


def labeled_rows(db_path: str, c1: float, c2: float) -> tuple[pd.DataFrame, dict]:
    """Analyst-labeled cases in PaySim format. Only the training period is kept."""
    skipped = {"no_transaction_stored": 0, "other_type": 0, "no_step": 0,
               "validation_period": 0, "test_period": 0}
    rows = []
    for item in DuckDBStorage(db_path).labeled_cases():
        t = item["txn"]
        if t is None:
            skipped["no_transaction_stored"] += 1
            continue
        if t["type"] not in tm.RISKY:
            skipped["other_type"] += 1
            continue
        step = t.get("step")
        if step is None:
            skipped["no_step"] += 1
            continue
        if step > c2:
            skipped["test_period"] += 1
            continue
        if step > c1:
            skipped["validation_period"] += 1
            continue
        rows.append({"step": step, "type": t["type"], "amount": t["amount"],
                     "oldbalanceOrg": t["old_balance_org"], "newbalanceOrig": t["new_balance_org"],
                     "oldbalanceDest": t["old_balance_dest"], "newbalanceDest": t["new_balance_dest"],
                     "isFraud": item["label"] == "fraud"})
    return pd.DataFrame(rows), skipped


def evaluate(clf, Xv, yv, Xt, yt) -> dict:
    p_va, p_te = clf.predict_proba(Xv)[:, 1], clf.predict_proba(Xt)[:, 1]
    review_thr = tm.threshold_at_fpr(p_va[~yv], 0.001)     # chosen on validation, never on test
    return {
        "pr_auc": float(average_precision_score(yt, p_te)),
        "recall_at_fpr_0.1": tm.recall_at_fpr(yt, p_te, 0.001),
        "recall_at_fpr_1": tm.recall_at_fpr(yt, p_te, 0.01),
        "review": tm.confusion(p_te >= review_thr, yt),
        "review_threshold": review_thr,
        "block_threshold": tm.threshold_at_fpr(p_va[~yv], 0.0001),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_path")
    ap.add_argument("--db", default=str(ROOT / "data" / "fraud.duckdb"))
    ap.add_argument("--baseline", default=str(ROOT / "models" / "no_origin"),
                    help="folder of the model currently being served (trained without labels)")
    ap.add_argument("--label-weight", type=float, default=5.0,
                    help="how much each analyst label counts relative to a PaySim row")
    ap.add_argument("--out", default=str(ROOT / "models"))
    ap.add_argument("--docs", default=str(ROOT / "docs"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    t0 = time.time()

    baseline_dir = Path(args.baseline)
    base_meta = json.loads((baseline_dir / "meta.json").read_text())
    names = base_meta["features"]
    if base_meta["feature_set"] not in FEATURE_SETS or FEATURE_SETS[base_meta["feature_set"]] != names:
        sys.exit("Baseline meta.json does not match the current feature definitions. Retrain it first.")

    df = tm.load(args.csv_path, 0)
    y_all = df["isFraud"].to_numpy().astype(bool)
    c1, c2 = np.quantile(df["step"].to_numpy(), [0.6, 0.8])
    if "split_steps" in base_meta and (base_meta["split_steps"]["train_max"], base_meta["split_steps"]["val_max"]) != (int(c1), int(c2)):
        sys.exit("The CSV split does not match the baseline's split. Use the same PaySim file.")
    tr = (df["step"] <= c1).to_numpy()
    va = ((df["step"] > c1) & (df["step"] <= c2)).to_numpy()
    te = (df["step"] > c2).to_numpy()

    X = compute_features(tm.feature_inputs(df), names)
    X_tr, X_va, X_te = X[tr], X[va], X[te]
    y_tr, y_va, y_te = y_all[tr], y_all[va], y_all[te]

    lab, skipped = labeled_rows(args.db, c1, c2)
    print(f"Analyst-labeled cases usable for training: {len(lab)}  (skipped: {skipped})")
    if lab.empty:
        if skipped["no_transaction_stored"]:
            sys.exit("Labeled cases exist, but none has a stored transaction. They were labeled before "
                     "transactions were stored with each case. Rebuild the stack (docker compose up --build) "
                     "and label new cases.")
        sys.exit("No usable labeled cases yet. Label some cases in the dashboard first.")
    X_lab = compute_features(tm.feature_inputs(lab), names)
    y_lab = lab["isFraud"].to_numpy().astype(bool)

    X_new = np.vstack([X_tr, X_lab])
    y_new = np.concatenate([y_tr, y_lab])
    w_new = np.concatenate([np.ones(len(y_tr)), np.full(len(y_lab), args.label_weight)])

    # ---- old model (no labels), loaded from disk ----
    old = xgb.XGBClassifier()
    old.load_model(str(baseline_dir / "model.json"))
    old_res = evaluate(old, X_va, y_va, X_te, y_te)

    # ---- new model: same hyperparameters as train_model.py, plus labeled cases ----
    pos, neg = int(y_new.sum()), int((~y_new).sum())
    new = xgb.XGBClassifier(
        n_estimators=400, max_depth=5, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=float(np.sqrt(neg / pos)), tree_method="hist", eval_metric="aucpr",
        early_stopping_rounds=30, random_state=args.seed, n_jobs=-1)
    new.fit(X_new, y_new, sample_weight=w_new, eval_set=[(X_va, y_va)], verbose=False)
    new_res = evaluate(new, X_va, y_va, X_te, y_te)

    # ---- report ----
    def row(name, r):
        rc = r["review"]
        return (f"| {name} | {r['pr_auc']:.4f} | {tm.fmt(r['recall_at_fpr_0.1'])} | "
                f"{tm.fmt(r['recall_at_fpr_1'])} | {tm.fmt(rc['precision'])} | {tm.fmt(rc['recall'])} | "
                f"{tm.fmt(rc['fpr'], nd=3)} |")

    table = ["| Model | PR-AUC | Recall @ FPR 0.1% | Recall @ FPR 1% | Precision (review) | Recall (review) | FPR (review) |",
             "|---|---|---|---|---|---|---|",
             row(f"served: {baseline_dir.name} (no labels)", old_res),
             row(f"retrained with {len(lab)} labeled cases", new_res)]
    print("\nTest period (PaySim, never used for training or labels)")
    print("\n".join(table))

    version = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    folder = Path(args.out) / f"retrained-{version}"
    folder.mkdir(parents=True, exist_ok=True)
    new.save_model(str(folder / "model.json"))
    meta = {"feature_set": base_meta["feature_set"], "features": names,
            "review_threshold": new_res["review_threshold"], "block_threshold": new_res["block_threshold"],
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "labeled_cases_used": int(len(lab)), "label_weight": args.label_weight,
            "baseline": str(baseline_dir), "split_steps": {"train_max": int(c1), "val_max": int(c2)},
            "skipped_labeled_cases": skipped, "xgboost_version": xgb.__version__}
    (folder / "meta.json").write_text(json.dumps(meta, indent=2))

    report = [f"# Retraining report {version}", "",
              f"Served model: `{baseline_dir}`. New model: `{folder}`.",
              f"Labeled cases used: {len(lab)} (weight {args.label_weight}). Skipped: {skipped}.", "",
              "## Test period (PaySim test slice)", "", *table, "",
              "## Caveats",
              "- Labeled cases come only from flagged transactions, so they teach the model about flagged cases.",
              "- If the labels came from the simulated analyst, the gain reflects simulator labels, not human judgement.",
              "- Early stopping uses the validation slice, so the new model's validation thresholds are slightly optimistic.",
              "- Promote the new model by editing `model.dir` in `rules.yaml`. Nothing is promoted automatically.", ""]
    (Path(args.docs) / f"retrain_{version}.md").write_text("\n".join(report))

    print(f"\nSaved {folder}. Report: {args.docs}/retrain_{version}.md. Done in {time.time() - t0:.0f}s.")


if __name__ == "__main__":
    main()