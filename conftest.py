"""
pytest configuration shared by all load tests.
asyncio_mode is set globally in pyproject.toml so no @pytest.mark.asyncio
decorator is needed on individual test functions.
"""
import os
import pytest
from dotenv import load_dotenv

load_dotenv()


@pytest.fixture(scope="session")
def env_config() -> dict:
    """
    Returns the resolved environment configuration used by every test.
    Fails early with a clear message if required vars are missing.
    """
    creds = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "")
    project = os.getenv("VERTEX_PROJECT", "")
    location = os.getenv("VERTEX_LOCATION", "us-central1")
    model = os.getenv("LITELLM_MODEL", "vertex_ai/gemini-3.1-flash-lite")

    if not creds or not os.path.exists(creds):
        pytest.fail(
            f"GOOGLE_APPLICATION_CREDENTIALS is not set or file not found: '{creds}'\n"
            "Check your .env file."
        )

    return {
        "creds": creds,
        "project": project,
        "location": location,
        "model": model,
        "total_requests": int(os.getenv("LOAD_TEST_TOTAL_REQUESTS", "300")),
        "duration_sec": float(os.getenv("LOAD_TEST_DURATION_SEC", "60.0")),
        "max_concurrency": int(os.getenv("LOAD_TEST_MAX_CONCURRENCY", "20")),
    }
