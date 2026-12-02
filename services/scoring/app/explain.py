"""Human-readable explanations for flagged transactions.

Each flagged transaction gets: the rules that fired (with a plain-English reason and the
numbers behind it), and, when a model is loaded, the model score plus the features that
pushed it up or down (TreeSHAP, in log-odds units).
"""


def _money(x: float) -> str:
    return f"{x:,.2f}"


RULE_WHY = {
    "account_drained": lambda t, p, v: (
        f"{t.type} of {_money(t.amount)} equals the account's entire balance "
        f"({_money(t.old_balance_org)}), leaving it empty"),
    "large_risky_amount": lambda t, p, v: (
        f"{t.type} of {_money(t.amount)} is at or above the large-amount threshold "
        f"of {_money(p['min_amount'])}"),
    "zero_amount": lambda t, p, v: (
        f"zero-amount {t.type}, which has only appeared in fraud in the training data"),
    "velocity_burst": lambda t, p, v: (
        f"{v.count(p['window_seconds'])} transactions from this account within "
        f"{p['window_seconds']} seconds (alert at {p['max_txns']})"),
    "velocity_amount": lambda t, p, v: (
        f"{v.count(p['window_seconds'])} transactions totalling {_money(v.total(p['window_seconds']))} "
        f"within {p['window_seconds'] // 60} minutes (alert at {_money(p['max_total'])})"),
}


def build_explanation(decision: str, risk: float, fired: list, txn, velocity, model, prob) -> dict:
    rules = []
    for rule in fired:
        if rule.name == "model_block":
            why = (f"ML model score {prob:.3f} is at or above the block threshold "
                   f"{model.block_threshold:.3f}")
        elif rule.name == "model_review":
            why = (f"ML model score {prob:.3f} is at or above the review threshold "
                   f"{model.review_threshold:.3f}")
        elif rule.name in RULE_WHY:
            why = RULE_WHY[rule.name](txn, rule.params, velocity)
        else:
            why = rule.name
        rules.append({"name": rule.name, "weight": rule.weight, "why": why})

    model_part = None
    if model is not None and prob is not None:
        model_part = {"score": round(prob, 5), "units": "log-odds", **model.explain(txn)}

    summary = f"{decision.upper()} (risk {risk:.2f}): " + "; ".join(r["why"] for r in rules)
    return {"decision": decision, "risk_score": round(risk, 3), "summary": summary,
            "rules": rules, "model": model_part}
