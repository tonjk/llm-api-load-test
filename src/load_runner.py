"""
Shared load test engine and result model.
Supports both the LiteLLM Router and the Direct httpx client.
"""
import asyncio
import time
import math
import httpx
from typing import Any, Callable, Coroutine
from litellm import Router


# ---------------------------------------------------------------------------
# Result Model
# ---------------------------------------------------------------------------

class LoadTestResult:
    """Aggregates raw per-request results into summary statistics."""

    def __init__(
        self,
        label: str,
        total_requests: int,
        total_duration: float,
        results: list[dict[str, Any]],
    ) -> None:
        self.label = label
        self.total_requests = total_requests
        self.total_duration = total_duration
        self.results = results

        self.successes = [r for r in results if r["status"] == "success"]
        self.failures = [r for r in results if r["status"] == "failed"]
        self.latencies = [r["latency"] for r in self.successes]

    @property
    def success_rate(self) -> float:
        return (len(self.successes) / self.total_requests * 100) if self.total_requests > 0 else 0.0

    @property
    def throughput(self) -> float:
        return (self.total_requests / self.total_duration) if self.total_duration > 0 else 0.0

    def get_percentile(self, p: float) -> float:
        if not self.latencies:
            return 0.0
        sorted_lat = sorted(self.latencies)
        k = (len(sorted_lat) - 1) * (p / 100.0)
        f = math.floor(k)
        c = math.ceil(k)
        if f == c:
            return sorted_lat[int(k)]
        return sorted_lat[int(f)] * (c - k) + sorted_lat[int(c)] * (k - f)

    def summary_dict(self) -> dict[str, Any]:
        avg_lat = sum(self.latencies) / len(self.latencies) if self.latencies else 0.0
        return {
            "label": self.label,
            "total_requests": self.total_requests,
            "successful_requests": len(self.successes),
            "failed_requests": len(self.failures),
            "success_rate_percent": round(self.success_rate, 2),
            "total_duration_sec": round(self.total_duration, 2),
            "throughput_req_per_sec": round(self.throughput, 2),
            "latency_avg_sec": round(avg_lat, 3),
            "latency_p50_sec": round(self.get_percentile(50), 3),
            "latency_p90_sec": round(self.get_percentile(90), 3),
            "latency_p99_sec": round(self.get_percentile(99), 3),
            "latency_min_sec": round(min(self.latencies), 3) if self.latencies else 0.0,
            "latency_max_sec": round(max(self.latencies), 3) if self.latencies else 0.0,
        }

    def print_summary(self) -> None:
        s = self.summary_dict()
        width = 58
        print("\n" + "=" * width)
        print(f"  📊 {s['label']}")
        print("=" * width)
        print(f"  Total Requests:       {s['total_requests']}")
        print(f"  Successful Requests:  {s['successful_requests']}  ({s['success_rate_percent']}%)")
        print(f"  Failed Requests:      {s['failed_requests']}")
        print(f"  Total Duration:       {s['total_duration_sec']}s")
        print(f"  Throughput:           {s['throughput_req_per_sec']} req/sec")
        print("-" * width)
        print(f"  Latency Min:          {s['latency_min_sec']}s")
        print(f"  Latency Avg:          {s['latency_avg_sec']}s")
        print(f"  Latency P50:          {s['latency_p50_sec']}s")
        print(f"  Latency P90:          {s['latency_p90_sec']}s")
        print(f"  Latency P99:          {s['latency_p99_sec']}s")
        print(f"  Latency Max:          {s['latency_max_sec']}s")
        print("=" * width + "\n")


# ---------------------------------------------------------------------------
# LiteLLM Router runner
# ---------------------------------------------------------------------------

async def _litellm_worker(
    router: Router,
    model_alias: str,
    request_id: int,
    semaphore: asyncio.Semaphore,
    prompt: str,
) -> dict[str, Any]:
    async with semaphore:
        start = time.perf_counter()
        try:
            response = await router.acompletion(
                model=model_alias,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=30,
            )
            elapsed = time.perf_counter() - start
            content = (response.choices[0].message.content or "").strip()
            return {"id": request_id, "status": "success", "latency": elapsed, "response": content}
        except Exception as exc:
            elapsed = time.perf_counter() - start
            return {"id": request_id, "status": "failed", "latency": elapsed, "error": str(exc)}


async def run_paced_load_test(
    router: Router,
    model_alias: str,
    total_requests: int = 300,
    duration_seconds: float = 60.0,
    max_concurrency: int = 20,
    prompt: str = "Return a 3-word response.",
    label: str = "LiteLLM Router Load Test",
) -> LoadTestResult:
    """
    Rate-paced async load test via LiteLLM Router.
    Emits `total_requests` spread evenly over `duration_seconds`.
    """
    semaphore = asyncio.Semaphore(max_concurrency)
    interval = duration_seconds / total_requests

    tasks: list[asyncio.Task] = []
    start_total = time.perf_counter()

    for i in range(1, total_requests + 1):
        target_time = start_total + (i - 1) * interval
        wait = target_time - time.perf_counter()
        if wait > 0:
            await asyncio.sleep(wait)
        tasks.append(asyncio.create_task(
            _litellm_worker(router, model_alias, i, semaphore, prompt)
        ))

    results = await asyncio.gather(*tasks)
    total_duration = time.perf_counter() - start_total
    return LoadTestResult(label=label, total_requests=total_requests, total_duration=total_duration, results=list(results))


# ---------------------------------------------------------------------------
# Direct httpx runner
# ---------------------------------------------------------------------------

async def run_direct_load_test(
    worker_fn: Callable[[int, asyncio.Semaphore], Coroutine[Any, Any, dict[str, Any]]],
    total_requests: int = 300,
    duration_seconds: float = 60.0,
    max_concurrency: int = 20,
    label: str = "Direct API Load Test",
) -> LoadTestResult:
    """
    Rate-paced async load test for the direct httpx client.
    Accepts a coroutine factory `worker_fn(request_id, semaphore)` so the
    caller keeps the httpx.AsyncClient open for the whole run.
    """
    semaphore = asyncio.Semaphore(max_concurrency)
    interval = duration_seconds / total_requests

    tasks: list[asyncio.Task] = []
    start_total = time.perf_counter()

    for i in range(1, total_requests + 1):
        target_time = start_total + (i - 1) * interval
        wait = target_time - time.perf_counter()
        if wait > 0:
            await asyncio.sleep(wait)
        tasks.append(asyncio.create_task(worker_fn(i, semaphore)))

    results = await asyncio.gather(*tasks)
    total_duration = time.perf_counter() - start_total
    return LoadTestResult(label=label, total_requests=total_requests, total_duration=total_duration, results=list(results))
