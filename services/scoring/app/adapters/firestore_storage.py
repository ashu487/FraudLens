"""Firestore storage for GCP (Cloud Run). Same behaviour as DuckDBStorage.

Collections
  scored/<txn_id>  every scored transaction. "Seen before?" is just "does this doc exist?"
  cases/<txn_id>   flagged transactions: analyst label, and the full transaction (payload)
  stats/totals     running counters, updated in the same transaction as each write

Analytics that need scanning (trends, history) belong in BigQuery, not here.

Composite index needed for list_cases (see infra/terraform):
  cases: status ASC, usable ASC, risk_score DESC, created_at ASC, txn_id ASC

Local testing: set FIRESTORE_EMULATOR_HOST (for example localhost:8081). The client
then talks to the emulator instead of Google Cloud, with no code change.
"""
import json
from datetime import datetime, timezone

from google.cloud import firestore

from app.adapters.storage import Storage


def _counters(txn, result) -> dict:
    """Running totals, as the same increments a DuckDB query would compute."""
    out = {f"decision_{result.decision}": firestore.Increment(1)}
    if txn.is_fraud is not None:
        flagged = result.decision != "approve"
        if txn.is_fraud:
            key = "tp" if flagged else "fn"
        else:
            key = "fp" if flagged else "tn"
        out[key] = firestore.Increment(1)
    return out


class FirestoreStorage(Storage):
    def __init__(self, project: str, database: str = "(default)"):
        self.db = firestore.Client(project=project, database=database)
        self.scored = self.db.collection("scored")
        self.cases = self.db.collection("cases")
        self.stats_ref = self.db.collection("stats").document("totals")

    def seen(self, txn_id: str) -> bool:
        return self.scored.document(txn_id).get().exists

    def save_if_new(self, txn, result) -> bool:
        now = datetime.now(timezone.utc)

        @firestore.transactional
        def write(transaction):
            ref = self.scored.document(txn.txn_id)
            if ref.get(transaction=transaction).exists:   # idempotency: already stored
                return False
            transaction.set(ref, {
                "txn_id": txn.txn_id, "type": txn.type, "amount": txn.amount,
                "account_id": txn.account_id, "risk_score": result.risk_score,
                "model_score": result.model_score, "decision": result.decision,
                "reasons": ";".join(result.reasons), "is_fraud": txn.is_fraud, "scored_at": now})
            counters = _counters(txn, result)
            if result.decision != "approve" and result.explanation:
                transaction.set(self.cases.document(txn.txn_id), {
                    "txn_id": txn.txn_id, "status": "open", "usable": True,
                    "decision": result.decision, "risk_score": result.risk_score,
                    "model_score": result.model_score, "type": txn.type, "amount": txn.amount,
                    "account_id": txn.account_id, "summary": result.explanation["summary"],
                    "explanation": result.explanation, "is_fraud": txn.is_fraud,
                    "analyst_label": None, "analyst_note": None, "reviewed_at": None,
                    "created_at": now, "payload": txn.model_dump_json()})
                counters["open_cases"] = firestore.Increment(1)
            transaction.set(self.stats_ref, counters, merge=True)
            return True

        return write(self.db.transaction())

    def stats(self) -> dict:
        s = self.stats_ref.get().to_dict() or {}
        n = lambda key: int(s.get(key, 0))  # noqa: E731
        tp, fp, fn, tn = n("tp"), n("fp"), n("fn"), n("tn")
        return {
            "by_decision": {d: n(f"decision_{d}") for d in ("approve", "review", "block")
                            if n(f"decision_{d}")},
            "open_cases": n("open_cases"),
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "recall": round(tp / (tp + fn), 4) if tp + fn else None,
            "false_positive_rate": round(fp / (fp + tn), 4) if fp + tn else None,
        }

    def recent(self, n: int = 20) -> list[dict]:
        query = self.scored.order_by("scored_at", direction=firestore.Query.DESCENDING).limit(n)
        return [doc.to_dict() for doc in query.stream()]

    def list_cases(self, status: str | None = "open", limit: int = 50, usable: bool = False) -> list[dict]:
        query = self.cases
        if status:
            query = query.where("status", "==", status)
        if usable:
            query = query.where("usable", "==", True)
        query = (query.order_by("risk_score", direction=firestore.Query.DESCENDING)
                      .order_by("created_at").order_by("txn_id").limit(limit))
        keep = ("txn_id", "status", "decision", "risk_score", "model_score", "type", "amount",
                "account_id", "summary", "created_at")
        return [{k: doc.to_dict().get(k) for k in keep} for doc in query.stream()]

    def get_case(self, txn_id: str) -> dict | None:
        snap = self.cases.document(txn_id).get()
        if not snap.exists:
            return None
        case = snap.to_dict()
        case["has_transaction"] = case.get("payload") is not None
        case.pop("payload", None)   # internal, used for retraining only
        case.pop("usable", None)
        return case

    def label_case(self, txn_id: str, label: str, note: str) -> str:
        now = datetime.now(timezone.utc)

        @firestore.transactional
        def write(transaction):
            ref = self.cases.document(txn_id)
            snap = ref.get(transaction=transaction)
            if not snap.exists:
                return "not_found"
            if (snap.to_dict() or {}).get("analyst_label") is not None:
                return "already_labeled"
            transaction.update(ref, {"analyst_label": label, "analyst_note": note,
                                     "reviewed_at": now, "status": "closed"})
            transaction.set(self.stats_ref, {"open_cases": firestore.Increment(-1)}, merge=True)
            return "ok"

        return write(self.db.transaction())

    def labeled_cases(self) -> list[dict]:
        out = []
        for doc in self.cases.where("status", "==", "closed").stream():
            data = doc.to_dict()
            payload = data.get("payload")
            out.append({"txn": json.loads(payload) if payload else None,
                        "label": data.get("analyst_label")})
        return out
