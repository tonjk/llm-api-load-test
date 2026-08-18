"""
TEST 2 — LiteLLM Router (WITH LiteLLM)
=========================================
Calls the same Vertex AI model through a LiteLLM Router instance.
This adds LiteLLM's routing, retry, and timeout layers.

Run:
    uv run pytest tests/test_2_litellm_router.py -v -s
"""
import asyncio
import pytest
from src.router_config import get_litellm_router
from src.load_runner import run_paced_load_test, _litellm_worker

PROMPT = "Reply with exactly: LITELLM_OK"
# # Test 2 — LiteLLM single-region router
# uv run pytest tests/test_2_litellm_router.py -v -s

# # Test 3 — LiteLLM 3-region router (us-central1 + us-east4 + europe-west1)
# uv run pytest tests/test_3_litellm_router_3regions.py -v -s

# # All 3 tests back-to-back for full comparison
# uv run pytest tests/ -v -s


# ---------------------------------------------------------------------------
# Module-scoped router fixture
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def router_setup(env_config):
    """Builds the LiteLLM Router once for the whole test module."""
    router, alias = get_litellm_router()
    return router, alias


# ---------------------------------------------------------------------------
# Smoke test — 1 request
# ---------------------------------------------------------------------------

async def test_litellm_smoke(router_setup):
    """Sends a single request through the LiteLLM Router to verify setup."""
    router, alias = router_setup
    semaphore = asyncio.Semaphore(1)

    res = await _litellm_worker(
        router=router,
        model_alias=alias,
        request_id=1,
        semaphore=semaphore,
        prompt=PROMPT,
    )

    assert res["status"] == "success", (
        f"LiteLLM Router smoke test failed.\nError: {res.get('error')}"
    )
    assert res["latency"] > 0

    print(f"\n✅ [Test 2 Smoke] LiteLLM → {res['response']!r}  ({res['latency']:.2f}s)")


# ---------------------------------------------------------------------------
# Load test — N requests paced over duration
# ---------------------------------------------------------------------------

async def test_litellm_load(router_setup, env_config):
    """
    Load test: sends LOAD_TEST_TOTAL_REQUESTS requests (default 300) spread
    evenly over LOAD_TEST_DURATION_SEC seconds (default 60) through the
    LiteLLM Router.  Success rate must be ≥ 95 %.
    """
    router, alias = router_setup
    n = env_config["total_requests"]
    dur = env_config["duration_sec"]
    concurrency = env_config["max_concurrency"]

    print(
        f"\n🚀 [Test 2 Load] LiteLLM Router — {n} requests in {dur}s "
        f"(concurrency: {concurrency})"
    )

    result = await run_paced_load_test(
        router=router,
        model_alias=alias,
        total_requests=n,
        duration_seconds=dur,
        max_concurrency=concurrency,
        prompt=PROMPT,
        label="TEST 2 — LiteLLM Router",
    )

    result.print_summary()

    assert result.total_requests == n
    assert result.success_rate >= 95.0, (
        f"LiteLLM Router success rate too low: {result.success_rate:.2f}%"
    )
