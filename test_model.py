import os
from google import genai
from google.genai import types

from dotenv import load_dotenv
load_dotenv()

def get_client() -> genai.Client:
    return genai.Client(
        vertexai=True,
        project=os.getenv("VERTEX_PROJECT"),
        location=os.getenv("VERTEX_LOCATION"),
    )


def list_models() -> None:
    """Print all available model names from Vertex AI."""
    client = get_client()
    print("\n── Available Models ──────────────────────")
    for model in client.models.list():
        print(f"  {model.name}")
    print("──────────────────────────────────────────\n")


def test_genai() -> None:
    """Send a single prompt and print the response."""
    client = get_client()
    prompt = "You are helpful assistant that can help user inquiry and can provide the answer in Thai"

    # response = client.models.generate_content(
    #     model="gemini-3.1-flash-lite",
    #     # model="gemini-3.1-flash-lite-preview",
    #     contents=prompt,
    #     config=types.GenerateContentConfig(
    #         temperature=0.7,
    #         max_output_tokens=256,
    #     ),
    # )
    chat = client.chats.create(
    model="gemini-3.1-flash-lite",
    config=types.GenerateContentConfig(
        max_output_tokens=256,
        temperature=0.7,
        thinking_config=types.ThinkingConfig(
            thinking_budget=0
        ),
        # system prompt
        system_instruction=prompt,
        # tools=[your_tools_here] 
    )
)
    response = chat.send_message("ขอ link google maps central festival chiang mai หน่อย")
    print("==="*60)
    print(response.text)
    print("==="*60)


if __name__ == "__main__":
    # list_models()
    test_genai()