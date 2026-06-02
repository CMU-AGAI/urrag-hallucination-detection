# ur_rag/telemetry.py
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any, Callable, Tuple
import json
import os
import time

try:
    import psutil
except Exception:
    psutil = None

try:
    import torch
except Exception:
    torch = None


@dataclass
class TelemetryRecord:
    timestamp_start: float
    timestamp_end: float
    latency_sec: float

    cpu_rss_mb_before: Optional[float] = None
    cpu_rss_mb_after: Optional[float] = None
    gpu_alloc_mb_before: Optional[float] = None
    gpu_alloc_mb_after: Optional[float] = None

    tier: Optional[str] = None
    query: Optional[str] = None
    extra: Optional[Dict[str, Any]] = None


def _get_cpu_rss_mb() -> Optional[float]:
    if psutil is None:
        return None
    p = psutil.Process(os.getpid())
    return p.memory_info().rss / (1024 ** 2)


def _get_gpu_alloc_mb() -> Optional[float]:
    if torch is None or not torch.cuda.is_available():
        return None
    return torch.cuda.memory_allocated() / (1024 ** 2)


def measure_call(
    tier: str,
    query: str,
    fn: Callable[[], Dict[str, Any]],
) -> Tuple[Dict[str, Any], TelemetryRecord]:
    """
    Run fn() and measure latency + memory around the call.
    fn() should not take arguments; close over what you need.
    """
    cpu_before = _get_cpu_rss_mb()
    gpu_before = _get_gpu_alloc_mb()
    t0 = time.perf_counter()

    out = fn()

    t1 = time.perf_counter()
    cpu_after = _get_cpu_rss_mb()
    gpu_after = _get_gpu_alloc_mb()

    rec = TelemetryRecord(
        timestamp_start=t0,
        timestamp_end=t1,
        latency_sec=t1 - t0,
        cpu_rss_mb_before=cpu_before,
        cpu_rss_mb_after=cpu_after,
        gpu_alloc_mb_before=gpu_before,
        gpu_alloc_mb_after=gpu_after,
        tier=tier,
        query=query,
        extra=None,
    )
    return out, rec


class TelemetryWriter:
    """
    Append TelemetryRecord as JSONL to a file.

    Usage:
        writer = TelemetryWriter("logs/telemetry.jsonl")
        out, rec = measure_call("cheap", q, lambda: run_cheap(q))
        writer.write(rec)
    """

    def __init__(self, path: str):
        self.path = path
        dirname = os.path.dirname(path)
        if dirname:
            os.makedirs(dirname, exist_ok=True)

    def write(self, rec: TelemetryRecord) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(rec)) + "\n")
