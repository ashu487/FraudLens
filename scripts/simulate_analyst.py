"""SIMULATED analyst, for bulk test data only.

Labels open cases through the scoring API using the simulator's ground truth (is_fraud),
flipping a small share of answers to mimic human mistakes. Real labels come from people
clicking Fraud / Legit in the dashboard. Results from this script must always be described as
simulated.

Usage (scoring service running):
    python scripts/simulate_analyst.py --limit 50 --noise 0.05
"""
import argparse
import json
import random
import urllib.error
import urllib.request


def call(method: str, url: str, body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--limit", type=int, default=50, help="how many open cases to label")
    ap.add_argument("--noise", type=float, default=0.05, help="probability the simulated analyst is wrong")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    _, open_cases = call("GET", f"{args.url}/cases?status=open&usable=true&limit=200")
    counts = {"fraud": 0, "legit": 0, "skipped": 0}
    for case in open_cases or []:
        if counts["fraud"] + counts["legit"] >= args.limit:
            break
        _, detail = call("GET", f"{args.url}/cases/{case['txn_id']}")
        truth = detail.get("is_fraud")
        if truth is None:          # real traffic has no ground truth, so leave it for a human
            counts["skipped"] += 1
            continue
        label = "fraud" if truth else "legit"
        if rng.random() < args.noise:
            label = "legit" if label == "fraud" else "fraud"
        status, _ = call("POST", f"{args.url}/cases/{case['txn_id']}/label",
                         {"label": label, "note": "SIMULATED analyst"})
        counts[label if status == 200 else "skipped"] += 1

    print(f"Simulated analyst finished: {counts['fraud']} fraud, {counts['legit']} legit, "
          f"{counts['skipped']} skipped (noise={args.noise})")


if __name__ == "__main__":
    main()