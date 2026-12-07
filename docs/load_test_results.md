# Load test results

Run 2026-12-05 20:42 on the author's laptop (local Docker, not cloud).

```
Mode: score   concurrency: 8   transactions: 5000
Wall time: 45.8 s   throughput: 109.1 txn/s = 6,547 txn/min
Responses: {'scored': 5000}
Successful (scored, duplicate or rejected): 5000 of 5000
Client latency (ms): p50 72.4  p95 87.0  p99 104.2  max 414.2
Server scoring latency (ms, last 5000 messages): p50 38.04  p95 55.29  p99 66.38

Handoff targets: throughput at least 1,000 txn/min; p95 under 200 ms.
  throughput target: MET
  p95 target: MET
```
