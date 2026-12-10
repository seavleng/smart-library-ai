from ollama import chat


MODEL_NAME = "qwen3:1.7b"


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

    return response.message.content.strip()
