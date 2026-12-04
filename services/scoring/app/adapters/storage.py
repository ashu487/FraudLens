"""Storage interface. DuckDB locally; BigQuery (analytics) + Firestore (cases) on GCP in Week 7."""
import json
import threading
from abc import ABC, abstractmethod
import duckdb
from app.models import Transaction, ScoreResult


class Storage(ABC):
    @abstractmethod
    def seen(self, txn_id: str) -> bool: ...

    @abstractmethod
    def save_if_new(self, txn: Transaction, result: ScoreResult) -> bool:
        """Atomically store the result (and, if flagged, its case). Returns False if the
        txn_id was already stored (idempotency)."""

    @abstractmethod
    def stats(self) -> dict: ...

    @abstractmethod
    def recent(self, n: int = 20) -> list[dict]: ...

    @abstractmethod
    def list_cases(self, status: str | None = "open", limit: int = 50, usable: bool = False) -> list[dict]: ...

    @abstractmethod
    def get_case(self, txn_id: str) -> dict | None: ...

    @abstractmethod
    def label_case(self, txn_id: str, label: str, note: str) -> str:
        """Record an analyst label and close the case. Returns 'ok', 'not_found'
        or 'already_labeled' (a label is never overwritten)."""

    @abstractmethod
    def labeled_cases(self) -> list[dict]:
        """Every analyst-labeled case, as [{"txn": <transaction dict or None>, "label": ...}, ...].
        Used for retraining; a None txn means the case cannot be used."""


class DuckDBStorage(Storage):
    def __init__(self, path: str):
        self.con = duckdb.connect(path)
        self.lock = threading.Lock()   # consumer callbacks run on multiple threads
        self.con.execute(
            """CREATE TABLE IF NOT EXISTS scored_transactions (
                txn_id VARCHAR PRIMARY KEY,
                type VARCHAR,
                amount DOUBLE,
                account_id VARCHAR,
                risk_score DOUBLE,
                decision VARCHAR,
                reasons VARCHAR,
                is_fraud BOOLEAN,
                scored_at TIMESTAMP DEFAULT current_timestamp
            )"""
        )
        self.con.execute("ALTER TABLE scored_transactions ADD COLUMN IF NOT EXISTS model_score DOUBLE")
        # analyst work queue; the label/note/reviewed_at columns are filled in Week 6
        self.con.execute(
            """CREATE TABLE IF NOT EXISTS cases (
                txn_id VARCHAR PRIMARY KEY,
                status VARCHAR DEFAULT 'open',
                decision VARCHAR,
                risk_score DOUBLE,
                model_score DOUBLE,
                type VARCHAR,
                amount DOUBLE,
                account_id VARCHAR,
                summary VARCHAR,
                explanation VARCHAR,
                is_fraud BOOLEAN,
                analyst_label VARCHAR,
                analyst_note VARCHAR,
                reviewed_at TIMESTAMP,
                created_at TIMESTAMP DEFAULT current_timestamp
            )"""
        )
        # full transaction (JSON), so a labeled case can be turned back into a training row
        self.con.execute("ALTER TABLE cases ADD COLUMN IF NOT EXISTS payload VARCHAR")

    def seen(self, txn_id: str) -> bool:
        with self.lock:
            return self.con.execute(
                "SELECT 1 FROM scored_transactions WHERE txn_id = ?", [txn_id]).fetchone() is not None

    def save_if_new(self, txn: Transaction, result: ScoreResult) -> bool:
        with self.lock:
            if self.con.execute(
                "SELECT 1 FROM scored_transactions WHERE txn_id = ?", [txn.txn_id]
            ).fetchone():
                return False
            self.con.execute("BEGIN TRANSACTION")   # result + case succeed or fail together
            try:
                self.con.execute(
                    """INSERT INTO scored_transactions
                       (txn_id, type, amount, account_id, risk_score, decision, reasons, is_fraud, model_score)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    [txn.txn_id, txn.type, txn.amount, txn.account_id, result.risk_score,
                     result.decision, ";".join(result.reasons), txn.is_fraud, result.model_score])
                if result.decision != "approve" and result.explanation:
                    self.con.execute(
                        """INSERT INTO cases (txn_id, decision, risk_score, model_score, type, amount,
                               account_id, summary, explanation, is_fraud, payload)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        [txn.txn_id, result.decision, result.risk_score, result.model_score, txn.type,
                         txn.amount, txn.account_id, result.explanation["summary"],
                         json.dumps(result.explanation), txn.is_fraud, txn.model_dump_json()])
                self.con.execute("COMMIT")
            except Exception:
                self.con.execute("ROLLBACK")
                raise
            return True

    def stats(self) -> dict:
        with self.lock:
            by_decision = dict(self.con.execute(
                "SELECT decision, count(*) FROM scored_transactions GROUP BY decision").fetchall())
            tp, fp, fn, tn = self.con.execute(
                """SELECT
                    coalesce(sum(CASE WHEN decision <> 'approve' AND is_fraud THEN 1 ELSE 0 END), 0),
                    coalesce(sum(CASE WHEN decision <> 'approve' AND NOT is_fraud THEN 1 ELSE 0 END), 0),
                    coalesce(sum(CASE WHEN decision = 'approve' AND is_fraud THEN 1 ELSE 0 END), 0),
                    coalesce(sum(CASE WHEN decision = 'approve' AND NOT is_fraud THEN 1 ELSE 0 END), 0)
                   FROM scored_transactions WHERE is_fraud IS NOT NULL"""
            ).fetchone()
            open_cases = self.con.execute("SELECT count(*) FROM cases WHERE status = 'open'").fetchone()[0]
        tp, fp, fn, tn = int(tp), int(fp), int(fn), int(tn)
        return {
            "by_decision": by_decision,
            "open_cases": int(open_cases),
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "recall": round(tp / (tp + fn), 4) if tp + fn else None,
            "false_positive_rate": round(fp / (fp + tn), 4) if fp + tn else None,
        }

    def recent(self, n: int = 20) -> list[dict]:
        with self.lock:
            cur = self.con.execute(
                "SELECT txn_id, type, amount, account_id, risk_score, model_score, decision, reasons, is_fraud "
                "FROM scored_transactions ORDER BY scored_at DESC LIMIT ?", [n])
            cols = [c[0] for c in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

    def list_cases(self, status: str | None = "open", limit: int = 50, usable: bool = False) -> list[dict]:
        sql = ("SELECT txn_id, status, decision, risk_score, model_score, type, amount, account_id, "
               "summary, created_at FROM cases")
        params: list = []
        if status:
            sql += " WHERE status = ?"
            params.append(status)
        if usable:   # only cases that have a stored transaction (usable for retraining)
            sql += (" AND" if status else " WHERE") + " payload IS NOT NULL"
        sql += " ORDER BY risk_score DESC, created_at ASC, txn_id ASC LIMIT ?"
        params.append(limit)
        with self.lock:
            cur = self.con.execute(sql, params)
            cols = [c[0] for c in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

    def get_case(self, txn_id: str) -> dict | None:
        with self.lock:
            cur = self.con.execute("SELECT * FROM cases WHERE txn_id = ?", [txn_id])
            row = cur.fetchone()
            if row is None:
                return None
            case = dict(zip([c[0] for c in cur.description], row))
        case["explanation"] = json.loads(case["explanation"]) if case["explanation"] else None
        case["has_transaction"] = case.get("payload") is not None   # True = usable for retraining
        case.pop("payload", None)
        return case

    def label_case(self, txn_id: str, label: str, note: str) -> str:
        with self.lock:
            row = self.con.execute("SELECT analyst_label FROM cases WHERE txn_id = ?", [txn_id]).fetchone()
            if row is None:
                return "not_found"
            if row[0] is not None:
                return "already_labeled"
            self.con.execute(
                """UPDATE cases SET analyst_label = ?, analyst_note = ?,
                   reviewed_at = current_timestamp, status = 'closed'
                   WHERE txn_id = ?""",
                [label, note, txn_id])
            return "ok"

    def labeled_cases(self) -> list[dict]:
        with self.lock:
            rows = self.con.execute(
                "SELECT payload, analyst_label FROM cases WHERE analyst_label IS NOT NULL").fetchall()
        # txn is None for cases labeled before transactions were stored with each case
        return [{"txn": json.loads(payload) if payload else None, "label": label} for payload, label in rows]


def get_storage(backend: str, **kw) -> Storage:
    if backend == "duckdb":
        return DuckDBStorage(kw["path"])
    if backend == "firestore":   # imported lazily, so local runs don't need the Google library
        from app.adapters.firestore_storage import FirestoreStorage
        return FirestoreStorage(kw["project"])
    raise ValueError(f"Unknown storage backend: {backend}")