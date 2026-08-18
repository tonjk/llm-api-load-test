"""
TEST 3 — LiteLLM Router (3 GCP Regions)
==========================================
Same model (gemini-3.1-flash-lite) distributed across 3 Vertex AI regions:
  • us-central1
  • us-east4
  • europe-west1

LiteLLM's simple-shuffle strategy spreads requests evenly across all three.

Run:
    uv run pytest tests/test_3_litellm_router_3regions.py -v -s
"""
import asyncio
import pytest
from src.multi_region_router import get_multi_region_router, DEFAULT_REGIONS
from src.load_runner import run_paced_load_test, _litellm_worker

PROMPT = "Reply with exactly: LITELLM_2REGION_OK"


# ---------------------------------------------------------------------------
# Module-scoped router fixture
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def multi_region_router_setup(env_config):
    """Builds the 3-region LiteLLM Router once for the whole test module."""
    router, alias, regions = get_multi_region_router(regions=DEFAULT_REGIONS)
    print(f"\n🌍 Multi-region router configured: {regions}")
    return router, alias, regions


# ---------------------------------------------------------------------------
# Smoke test — 1 request
# ---------------------------------------------------------------------------

async def test_litellm_3region_smoke(multi_region_router_setup):
    """Sends a single request through the 3-region router to verify routing."""
    router, alias, regions = multi_region_router_setup
    semaphore = asyncio.Semaphore(1)

    res = await _litellm_worker(
        router=router,
        model_alias=alias,
        request_id=1,
        semaphore=semaphore,
        prompt=PROMPT,
    )

    assert res["status"] == "success", (
        f"3-region smoke test failed.\nError: {res.get('error')}\n"
        f"Regions: {regions}"
    )
    assert res["latency"] > 0

    print(
        f"\n✅ [Test 3 Smoke] LiteLLM 2-region → {res['response']!r}  "
        f"({res['latency']:.2f}s)"
    )


# ---------------------------------------------------------------------------
# Load test — N requests paced over duration
# ---------------------------------------------------------------------------

async def test_litellm_3region_load(multi_region_router_setup, env_config):
    """
    Load test: sends LOAD_TEST_TOTAL_REQUESTS requests (default 300) spread
    evenly over LOAD_TEST_DURATION_SEC seconds across 3 GCP regions.
    Success rate must be ≥ 95 %.
    """
    router, alias, regions = multi_region_router_setup
    n = env_config["total_requests"]
    dur = env_config["duration_sec"]
    concurrency = env_config["max_concurrency"]

    print(
        f"\n🚀 [Test 3 Load] LiteLLM 2-region — {n} requests in {dur}s "
        f"(concurrency: {concurrency})\n"
        f"   Regions: {', '.join(regions)}"
    )

    result = await run_paced_load_test(
        router=router,
        model_alias=alias,
        total_requests=n,
        duration_seconds=dur,
        max_concurrency=concurrency,
        prompt=PROMPT,
        label=f"TEST 2 — LiteLLM Router (2 Regions: {', '.join(regions)})",
    )

    result.print_summary()

    assert result.total_requests == n
    assert result.success_rate >= 95.0, (
        f"3-region router success rate too low: {result.success_rate:.2f}%"
    )
