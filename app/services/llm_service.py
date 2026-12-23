from ollama import chat

from app.core.config import get_settings

MODEL_NAME = get_settings().llm_model_name


def generate_response(
    prompt: str,
    system_prompt: str | None = None,
) -> str:
    """
    Generate a response using a local Ollama model.
    """

    if not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    messages = []

    if system_prompt:
        messages.append({
            "role": "system",
            "content": system_prompt,
        })

    messages.append({
        "role": "user",
        "content": prompt,
    })

    response = chat(
        model=MODEL_NAME,
        messages=messages,
    )

    answer = response.message.content.strip()

    if not answer:
        raise RuntimeError("LLM returned an empty response.")

    return answer
