"""
TEST 1 — Direct Gemini API (NO LiteLLM)
=========================================
Calls Vertex AI generateContent REST endpoint directly via httpx + google-auth.
No LiteLLM or Google SDK involved.

Run:
    uv run pytest tests/test_1_direct_no_litellm.py -v -s
"""
import asyncio
import httpx
import pytest
from src.direct_client import DirectGeminiClient
from src.load_runner import run_direct_load_test

PROMPT = "Reply with exactly: DIRECT_OK"


# ---------------------------------------------------------------------------
# Smoke test — 1 request
# ---------------------------------------------------------------------------

async def test_direct_smoke(env_config):
    """Sends a single direct request to verify credentials and connectivity."""
    client = DirectGeminiClient()

    async with httpx.AsyncClient() as http:
        res = await client.generate_content(http, prompt=PROMPT)

    assert res["status"] == "success", (
        f"Direct smoke test failed.\nError: {res.get('error')}\n"
        f"Model: {client.model} | Project: {client.project_id} | Location: {client.location}"
    )
    assert res["latency"] > 0

    print(f"\n✅ [Test 1 Smoke] Direct → {res['response']!r}  ({res['latency']:.2f}s)")


# ---------------------------------------------------------------------------
# Load test — N requests paced over duration
# ---------------------------------------------------------------------------

async def test_direct_load(env_config):
    """
    Load test: sends LOAD_TEST_TOTAL_REQUESTS requests (default 300) spread
    evenly over LOAD_TEST_DURATION_SEC seconds (default 60) using the direct
    httpx client.  Success rate must be ≥ 95 %.
    """
    n = env_config["total_requests"]
    dur = env_config["duration_sec"]
    concurrency = env_config["max_concurrency"]

    print(
        f"\n🚀 [Test 1 Load] Direct API — {n} requests in {dur}s "
        f"(concurrency: {concurrency})"
    )

    client = DirectGeminiClient()

    async with httpx.AsyncClient() as http:
        async def worker(req_id: int, semaphore: asyncio.Semaphore):
            async with semaphore:
                return await client.generate_content(http, prompt=PROMPT)

        result = await run_direct_load_test(
            worker_fn=worker,
            total_requests=n,
            duration_seconds=dur,
            max_concurrency=concurrency,
            label="TEST 1 — Direct Gemini API (NO LiteLLM)",
        )

    result.print_summary()

    assert result.total_requests == n
    assert result.success_rate >= 95.0, (
        f"Direct API success rate too low: {result.success_rate:.2f}%  "
        f"({result.failures[0].get('error', '')} ...)"
    )
