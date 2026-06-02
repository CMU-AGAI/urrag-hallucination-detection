#!/usr/bin/env python
# scripts/online/aggregate_telemetry.py
"""
Aggregate telemetry.jsonl into simple cost summaries.

This does NOT know ground-truth correctness, so it cannot compute
risk directly. The intended use is:

  * Use eval_policy.py on val pickles to get risk/coverage metrics.
  * Use this script on telemetry logs (from inference_entrypoint.py)
    to get latency / memory stats per decision type.
  * Combine the two in your paper/plots as "risk vs cost".

TelemetryRecord fields (see telemetry.py):
  * latency_sec
  * cpu_rss_mb_before / after
  * gpu_alloc_mb_before / after
  * tier (here: "controller")
  * extra.tier_decision ("cheap" / "expensive" / "abstain")
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from typing import Dict, Any, List


def load_records(path: str) -> List[Dict[str, Any]]:
    recs: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            recs.append(json.loads(line))
    return recs


def summarize(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"count": 0}
    vs = sorted(values)
    n = len(vs)

    def pct(p: float) -> float:
        if n == 1:
            return vs[0]
        idx = min(n - 1, max(0, int(round(p * (n - 1)))))
        return vs[idx]

    mean = sum(vs) / n
    return {
        "count": n,
        "mean": mean,
        "p50": pct(0.50),
        "p90": pct(0.90),
        "p95": pct(0.95),
        "min": vs[0],
        "max": vs[-1],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--telemetry_path", required=True)
    args = parser.parse_args()

    recs = load_records(args.telemetry_path)
    if not recs:
        print(f"[aggregate_telemetry] no records in {args.telemetry_path}")
        return

    # Group by decision: cheap / expensive / abstain / other
    groups: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))

    for rec in recs:
        tier = rec.get("tier")
        if tier != "controller":
            # Skip internal cheap/exp tier timing if you log them separately in future
            continue

        extra = rec.get("extra") or {}
        decision = extra.get("tier_decision") or "unknown"

        latency_sec = rec.get("latency_sec")
        if latency_sec is not None and not math.isnan(latency_sec):
            groups[decision]["latency_ms"].append(latency_sec * 1000.0)

        cpu_before = rec.get("cpu_rss_mb_before")
        cpu_after = rec.get("cpu_rss_mb_after")
        if cpu_before is not None and cpu_after is not None:
            groups[decision]["cpu_delta_mb"].append(cpu_after - cpu_before)

        gpu_before = rec.get("gpu_alloc_mb_before")
        gpu_after = rec.get("gpu_alloc_mb_after")
        if gpu_before is not None and gpu_after is not None:
            groups[decision]["gpu_delta_mb"].append(gpu_after - gpu_before)

    print(f"[aggregate_telemetry] {len(recs)} total records (controller tier only)")
    for decision, metrics in groups.items():
        print(f"\nDecision = {decision!r}")
        for name, values in metrics.items():
            s = summarize(values)
            print(
                f"  {name}: "
                f"count={s['count']} "
                f"mean={s.get('mean', float('nan')):.2f} "
                f"p50={s.get('p50', float('nan')):.2f} "
                f"p90={s.get('p90', float('nan')):.2f} "
                f"p95={s.get('p95', float('nan')):.2f} "
                f"min={s.get('min', float('nan')):.2f} "
                f"max={s.get('max', float('nan')):.2f}"
            )


if __name__ == "__main__":  # pragma: no cover
    main()
