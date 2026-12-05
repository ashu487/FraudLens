"""Load test for the scoring service (HTTP level). Standard library only.

Sends unique transactions with several concurrent workers, then reports:
  * throughput (transactions per second and per minute)
  * client-side latency (what a caller sees: p50, p95, p99, max)
  * the service's own scoring latency, read from /stats

Numbers describe the machine they ran on (your laptop, locally). They are not cloud numbers.

For clean numbers, start from an empty database and an idle stack first:
    docker compose down
    Remove-Item data\\fraud.duckdb*
    docker compose up --build -d
    python scripts\\load_test.py --total 5000 --concurrency 8 --report

Modes:
    --mode score  POST /score (default, simplest)
    --mode push   POST /pubsub/push (the Pub/Sub push path, with base64 envelopes)
"""
import argparse
import base64
import json
import random
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
import http.client

ROOT = Path(__file__).resolve().parents[1]


def make_txn(rng: random.Random) -> dict:
    old = round(rng.uniform(1_000, 500_000), 2)
    if rng.random() < 0.02:            # 2% drained accounts, so the rules have work to do
        amount, new_org = old, 0.0
    else:
        amount = round(rng.uniform(1, old), 2)
        new_org = round(old - amount, 2)
    return {"txn_id": str(uuid.uuid4()), "type": rng.choice(["TRANSFER", "CASH_OUT"]),
            "amount": amount, "account_id": f"C{rng.randint(1, 100_000)}",
            "dest_id": f"M{rng.randint(1, 100_000)}", "old_balance_org": old, "new_balance_org": new_org,
            "old_balance_dest": 0.0, "new_balance_dest": 0.0, "step": rng.randint(1, 743),
            "timestamp": datetime.now(timezone.utc).isoformat()}


def envelope(txn: dict) -> dict:
    return {"message": {"data": base64.b64encode(json.dumps(txn).encode()).decode(),
                        "messageId": txn["txn_id"]}}


def percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    return sorted_vals[min(len(sorted_vals) - 1, int(round(q * (len(sorted_vals) - 1))))]


def worker(host, port, path, bodies, results, lock):
    conn = http.client.HTTPConnection(host, port, timeout=10)
    local = []
    for body in bodies:
        t0 = time.perf_counter()
        try:
            conn.request("POST", path, body=json.dumps(body), headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            data = resp.read()
            elapsed = time.perf_counter() - t0
            status = json.loads(data).get("status") if resp.status == 200 else f"http {resp.status}"
            local.append((elapsed, status))
        except (OSError, http.client.HTTPException, ValueError) as exc:
            local.append((time.perf_counter() - t0, f"error: {type(exc).__name__}"))
            conn.close()
            conn = http.client.HTTPConnection(host, port, timeout=10)   # reconnect and carry on
    conn.close()
    with lock:
        results.extend(local)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--total", type=int, default=5000)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--mode", choices=["score", "push"], default="score")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--report", action="store_true", help="also write docs/load_test_results.md")
    args = ap.parse_args()

    parts = urlsplit(args.url)
    host, port = parts.hostname, parts.port or 80
    path = "/score" if args.mode == "score" else "/pubsub/push"

    rng = random.Random(args.seed)
    txns = [make_txn(rng) for _ in range(args.total)]          # generated before the clock starts
    bodies = txns if args.mode == "score" else [envelope(t) for t in txns]
    chunks = [bodies[i::args.concurrency] for i in range(args.concurrency)]

    results, lock = [], threading.Lock()
    threads = [threading.Thread(target=worker, args=(host, port, path, c, results, lock)) for c in chunks]
    t_start = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t_start

    latencies = sorted(e for e, _ in results)
    statuses = {}
    for _, s in results:
        statuses[s] = statuses.get(s, 0) + 1
    ok = sum(n for s, n in statuses.items() if s in ("scored", "duplicate", "rejected"))
    tps = len(results) / wall if wall else 0.0

    conn = http.client.HTTPConnection(host, port, timeout=10)
    conn.request("GET", "/stats")
    server = json.loads(conn.getresponse().read())
    server_lat = server.get("latency_ms", {})

    lines = [
        f"Mode: {args.mode}   concurrency: {args.concurrency}   transactions: {len(results)}",
        f"Wall time: {wall:.1f} s   throughput: {tps:.1f} txn/s = {tps * 60:,.0f} txn/min",
        f"Responses: {statuses}",
        f"Successful (scored, duplicate or rejected): {ok} of {len(results)}",
        "Client latency (ms): "
        f"p50 {percentile(latencies, 0.50) * 1000:.1f}  p95 {percentile(latencies, 0.95) * 1000:.1f}  "
        f"p99 {percentile(latencies, 0.99) * 1000:.1f}  max {latencies[-1] * 1000:.1f}",
        f"Server scoring latency (ms, last {server_lat.get('count', 0)} messages): "
        f"p50 {server_lat.get('p50')}  p95 {server_lat.get('p95')}  p99 {server_lat.get('p99')}",
        "",
        "Handoff targets: throughput at least 1,000 txn/min; p95 under 200 ms.",
        f"  throughput target: {'MET' if tps * 60 >= 1000 else 'NOT MET'}",
        f"  p95 target: {'MET' if percentile(latencies, 0.95) * 1000 < 200 else 'NOT MET'}",
    ]
    text = "\n".join(lines)
    print(text)

    if args.report:
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        out = ROOT / "docs" / "load_test_results.md"
        out.write_text(f"# Load test results\n\nRun {stamp} on the author's laptop (local Docker, not cloud).\n\n"
                       "```\n" + text + "\n```\n")
        print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
