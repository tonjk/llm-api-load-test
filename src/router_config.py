"""
LiteLLM Router configuration for Vertex AI / gemini-2.5-flash-lite.
Single-region, straightforward — no multi-region complexity.
"""
import os
import json
from dotenv import load_dotenv
from litellm import Router

load_dotenv()


def get_litellm_router() -> tuple[Router, str]:
    """
    Builds and returns a LiteLLM Router pointing at the model defined in
    LITELLM_MODEL (default: vertex_ai/gemini-2.5-flash-lite) using the
    service-account JSON at GOOGLE_APPLICATION_CREDENTIALS.

    Returns:
        (router, model_alias) — pass both to run_paced_load_test().
    """
    creds_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "")
    project_id = os.getenv("VERTEX_PROJECT", "")
    location = os.getenv("VERTEX_LOCATION", "us-central1")
    model_name = os.getenv("LITELLM_MODEL", "vertex_ai/gemini-2.5-flash-lite")

    if not creds_path or not os.path.exists(creds_path):
        raise FileNotFoundError(
            f"GOOGLE_APPLICATION_CREDENTIALS not found: '{creds_path}'. "
            "Set the env var to a valid service-account JSON path."
        )

    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = creds_path

    # Auto-detect project_id from credentials JSON if not set explicitly
    if not project_id:
        try:
            with open(creds_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                project_id = data.get("project_id", "")
        except Exception:
            pass

    if not project_id:
        raise ValueError(
            "Could not determine GCP project_id. "
            "Set VERTEX_PROJECT in .env or include it in the credentials JSON."
        )

    litellm_params: dict = {
        "model": model_name,
        "vertex_project": project_id,
        "vertex_location": location,
    }

    model_list = [
        {
            "model_name": "target-model",
            "litellm_params": litellm_params,
        }
    ]

    router = Router(
        model_list=model_list,
        routing_strategy="simple-shuffle",
        num_retries=3,
        timeout=30,
    )

    return router, "target-model"
