"""
LiteLLM Router configured across 3 GCP regions for the same model.
Enables load balancing and regional failover via simple-shuffle strategy.
"""
import os
import json
from dotenv import load_dotenv
from litellm import Router

load_dotenv()

# Regions that support gemini-2.5-flash-lite on Vertex AI
DEFAULT_REGIONS = ["us", "eu"]


def get_multi_region_router(
    regions: list[str] | None = None,
) -> tuple[Router, str, list[str]]:
    """
    Builds a LiteLLM Router that spreads requests across `regions` for the
    model specified by LITELLM_MODEL (default: vertex_ai/gemini-2.5-flash-lite).

    Returns:
        (router, model_alias, regions_used)
    """
    if regions is None:
        regions = DEFAULT_REGIONS

    creds_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "")
    project_id = os.getenv("VERTEX_PROJECT", "")
    model_name = os.getenv("LITELLM_MODEL")

    if not creds_path or not os.path.exists(creds_path):
        raise FileNotFoundError(
            f"GOOGLE_APPLICATION_CREDENTIALS not found: '{creds_path}'. "
            "Set the env var to a valid service-account JSON path."
        )

    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = creds_path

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

    model_list = [
        {
            "model_name": "gemini-3-region",
            "litellm_params": {
                "model": model_name,
                "vertex_project": project_id,
                "vertex_location": region,
            },
        }
        for region in regions
    ]

    router = Router(
        model_list=model_list,
        routing_strategy="latency-based-routing", #"simple-shuffle",
        num_retries=2,
        timeout=30,
    )

    return router, "gemini-3-region", regions
