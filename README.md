# LLM API Load Test — Direct vs LiteLLM Router

Compares performance of **three call paths** to the same Vertex AI model (`gemini-2.5-flash-lite`):

| | Test 1 | Test 2 | Test 3 |
|---|---|---|---|
| **Path** | Direct REST (`httpx` + `google-auth`) | LiteLLM Router | LiteLLM Router — 3 regions |
| **LiteLLM** | ❌ No | ✅ Yes | ✅ Yes |
| **Regions** | `us-central1` | `us-central1` | `us-central1` + `us-east4` + `europe-west1` |
| **Model** | `vertex_ai/gemini-2.5-flash-lite` | `vertex_ai/gemini-2.5-flash-lite` | `vertex_ai/gemini-2.5-flash-lite` |

---

## Prerequisites

- Python 3.12+
- [`uv`](https://docs.astral.sh/uv/) installed
- A GCP service-account JSON with Vertex AI access

## Setup

```bash
# 1. Install dependencies
uv sync

# 2. Configure environment
cp .env.example .env
# Edit .env — set GOOGLE_APPLICATION_CREDENTIALS, VERTEX_PROJECT, VERTEX_LOCATION
```

### `.env` example

```dotenv
GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account.json
LITELLM_MODEL=vertex_ai/gemini-2.5-flash-lite
VERTEX_PROJECT=my-gcp-project
VERTEX_LOCATION=us-central1

# Load test parameters (optional)
LOAD_TEST_TOTAL_REQUESTS=300
LOAD_TEST_DURATION_SEC=60.0
LOAD_TEST_MAX_CONCURRENCY=20
```

---

## Running the Tests

### Test 1 — Direct API (no LiteLLM)

```bash
uv run pytest tests/test_1_direct_no_litellm.py -v -s
```

### Test 2 — LiteLLM Router (single region)

```bash
uv run pytest tests/test_2_litellm_router.py -v -s
```

### Test 3 — LiteLLM Router (3 regions)

```bash
uv run pytest tests/test_3_litellm_router_3regions.py -v -s
```

### All tests (full comparison)

```bash
uv run pytest tests/ -v -s
```

---

## Output

Each test prints a summary table like:

```
==========================================================
  📊 TEST 1 — Direct Gemini API (NO LiteLLM)
==========================================================
  Total Requests:       300
  Successful Requests:  298  (99.33%)
  Failed Requests:      2
  Total Duration:       61.4s
  Throughput:           4.89 req/sec
----------------------------------------------------------
  Latency Min:          0.312s
  Latency Avg:          0.874s
  Latency P50:          0.841s
  Latency P90:          1.312s
  Latency P99:          2.104s
  Latency Max:          3.501s
==========================================================
```

---

## Project Structure

```
llm-api-load-test/
├── .env                               # Your local config (git-ignored)
├── .env.example                       # Template
├── conftest.py                        # Shared pytest fixtures & env validation
├── pyproject.toml
├── src/
│   ├── direct_client.py               # Direct httpx Vertex AI client
│   ├── load_runner.py                 # Shared load engine + LoadTestResult
│   ├── router_config.py              # LiteLLM Router factory (single region)
│   └── multi_region_router.py        # LiteLLM Router factory (3 regions)
└── tests/
    ├── test_1_direct_no_litellm.py        # Test 1: direct REST
    ├── test_2_litellm_router.py           # Test 2: LiteLLM single-region
    └── test_3_litellm_router_3regions.py  # Test 3: LiteLLM 3-region
```
