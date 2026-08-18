"""
Direct Gemini client using raw httpx + google-auth — NO LiteLLM.
Connects to Vertex AI REST endpoint using a service account JSON file.
"""
import os
import time
import asyncio
import httpx
from typing import Any
from dotenv import load_dotenv
import google.auth
import google.auth.transport.requests

load_dotenv()


class DirectGeminiClient:
    """
    Async Gemini client that calls the Vertex AI generateContent REST API
    directly via httpx — no LiteLLM or SDK involved.
    """

    def __init__(self) -> None:
        self.creds_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "")
        self.project_id = os.getenv("VERTEX_PROJECT", "")
        self.location = os.getenv("VERTEX_LOCATION", "us-central1")

        # Strip litellm-style prefixes so we get the bare model name
        raw_model = os.getenv("LITELLM_MODEL", "vertex_ai/gemini-2.5-flash-lite")
        self.model = raw_model.replace("vertex_ai/", "").replace("gemini/", "")

        self._credentials: google.auth.credentials.Credentials | None = None
        self._load_credentials()

    # ------------------------------------------------------------------
    # Credential bootstrap
    # ------------------------------------------------------------------

    def _load_credentials(self) -> None:
        if not self.creds_path or not os.path.exists(self.creds_path):
            raise FileNotFoundError(
                f"GOOGLE_APPLICATION_CREDENTIALS not found: '{self.creds_path}'. "
                "Set the env var to a valid service-account JSON path."
            )

        import json
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = self.creds_path

        self._credentials, detected_project = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
        if not self.project_id and detected_project:
            self.project_id = detected_project

        if not self.project_id:
            # Fall back to reading project_id from the JSON directly
            try:
                with open(self.creds_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.project_id = data.get("project_id", "")
            except Exception:
                pass

        if not self.project_id:
            raise ValueError(
                "Could not determine GCP project_id. "
                "Set VERTEX_PROJECT in .env or include it in the credentials JSON."
            )

    def _get_access_token(self) -> str:
        assert self._credentials is not None
        request = google.auth.transport.requests.Request()
        self._credentials.refresh(request)
        return str(self._credentials.token)

    # ------------------------------------------------------------------
    # Core request
    # ------------------------------------------------------------------

    async def generate_content(
        self,
        client: httpx.AsyncClient,
        prompt: str = "Return a 3-word response.",
    ) -> dict[str, Any]:
        """
        Sends a single async HTTP POST to the Vertex AI generateContent endpoint.
        Returns a dict with keys: status, latency, response (or error).
        """
        start = time.perf_counter()

        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"maxOutputTokens": 30},
        }

        url = (
            f"https://{self.location}-aiplatform.googleapis.com/v1/"
            f"projects/{self.project_id}/locations/{self.location}/"
            f"publishers/google/models/{self.model}:generateContent"
        )

        try:
            token = await asyncio.to_thread(self._get_access_token)
            headers = {
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            }
            response = await client.post(url, json=payload, headers=headers, timeout=30.0)
            elapsed = time.perf_counter() - start

            if response.status_code == 200:
                data = response.json()
                try:
                    text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                except (KeyError, IndexError):
                    text = str(data)
                return {"status": "success", "latency": elapsed, "response": text}

            return {
                "status": "failed",
                "latency": elapsed,
                "error": f"HTTP {response.status_code}: {response.text[:200]}",
            }

        except Exception as exc:
            elapsed = time.perf_counter() - start
            return {"status": "failed", "latency": elapsed, "error": str(exc)}
