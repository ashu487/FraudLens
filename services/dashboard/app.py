"""FraudLens analyst console.

Talks to the scoring service over HTTP only. It never opens the DuckDB file, because the
scoring service holds that file open for writing.
"""
import os

import pandas as pd
import requests
import streamlit as st

API = os.getenv("SCORING_URL", "http://localhost:8080").rstrip("/")
TIMEOUT = 5

st.set_page_config(page_title="FraudLens", layout="wide")


def api(method, path, **kwargs):
    return requests.request(method, f"{API}{path}", timeout=TIMEOUT, **kwargs)


def pct(value):
    return "n/a" if value is None else f"{value * 100:.2f}%"


st.title("FraudLens analyst console")

try:
    stats = api("GET", "/stats").json()
    health = api("GET", "/health").json()
except requests.RequestException as exc:
    st.error(f"Cannot reach the scoring service at {API} ({exc}). Is `docker compose up` running?")
    st.stop()

open_cases = api("GET", "/cases", params={"status": "open", "limit": 200}).json()
closed_cases = api("GET", "/cases", params={"status": "closed", "limit": 200}).json()
latency = stats.get("latency_ms", {})

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Precision", pct(stats["precision"]))
k2.metric("Recall", pct(stats["recall"]))
k3.metric("False positive rate", pct(stats["false_positive_rate"]))
k4.metric("p95 latency", "n/a" if latency.get("p95") is None else f"{latency['p95']} ms")
k5.metric("Open cases", stats["open_cases"])
k6.metric("Labeled cases", len(closed_cases))
st.caption(
    f"Model loaded: {health['model_loaded']}. Precision, recall and FPR use the simulator's "
    "ground-truth labels. In production they would come from analyst labels, and real precision "
    "would be far lower because real fraud is much rarer than the simulated 5%."
)

st.subheader("Open case queue")
if not open_cases:
    st.info("No open cases. Let the simulator run, or POST a transaction to /score.")
    st.stop()

queue = pd.DataFrame(open_cases)[["txn_id", "decision", "risk_score", "model_score", "type", "amount", "summary"]]
st.dataframe(queue, hide_index=True)

chosen = st.selectbox("Case to review", [c["txn_id"] for c in open_cases])
case = api("GET", f"/cases/{chosen}").json()
expl = case.get("explanation") or {}

left, right = st.columns([3, 2])

with left:
    st.markdown(f"**{case['summary']}**")
    st.write(
        f"Decision: **{case['decision']}** · risk score {case['risk_score']:.2f} · "
        f"amount {case['amount']:,.2f} · type {case['type']}"
    )
    rules = pd.DataFrame(expl.get("rules", []))
    if rules.empty:
        st.write("No rule fired. This decision came from the model alone.")
    else:
        st.dataframe(rules, hide_index=True)
    with st.expander("Model explanation (SHAP contributions)"):
        st.json(expl.get("model") or {"model": "not run for this transaction"})

with right:
    st.markdown("**Analyst verdict**")
    note = st.text_area("Note (optional)", key=f"note-{chosen}", max_chars=500)
    b1, b2 = st.columns(2)
    for label, col in (("fraud", b1), ("legit", b2)):
        if col.button(label.capitalize(), key=f"{label}-{chosen}", use_container_width=True):
            resp = api("POST", f"/cases/{chosen}/label", json={"label": label, "note": note})
            if resp.status_code == 200:
                st.toast(f"Labeled {label}. The case has left the queue.")
                st.rerun()
            elif resp.status_code == 409:
                st.warning("This case was already labeled.")
            else:
                st.error(f"Label failed ({resp.status_code}): {resp.text}")
