from types import SimpleNamespace

import pytest

from app.services import llm_service


def test_generate_response(monkeypatch):
    def fake_chat(model, messages):
        assert model == llm_service.MODEL_NAME
        assert messages == [
            {
                "role": "user",
                "content": "What is AI?",
            }
        ]

        return SimpleNamespace(
            message=SimpleNamespace(
                content="Artificial Intelligence."
            )
        )

    monkeypatch.setattr(llm_service, "chat", fake_chat)

    result = llm_service.generate_response("What is AI?")

    assert result == "Artificial Intelligence."


def test_generate_response_with_system_prompt(monkeypatch):
    def fake_chat(model, messages):
        assert messages == [
            {
                "role": "system",
                "content": "Answer in English.",
            },
            {
                "role": "user",
                "content": "What is AI?",
            },
        ]

        return SimpleNamespace(
            message=SimpleNamespace(content="AI answer.")
        )

    monkeypatch.setattr(llm_service, "chat", fake_chat)

    result = llm_service.generate_response(
        prompt="What is AI?",
        system_prompt="Answer in English.",
    )

    assert result == "AI answer."


def test_generate_response_without_system_prompt(monkeypatch):
    captured_messages = []

    def fake_chat(model, messages):
        captured_messages.extend(messages)

        return SimpleNamespace(
            message=SimpleNamespace(content="Test answer.")
        )

    monkeypatch.setattr(llm_service, "chat", fake_chat)

    llm_service.generate_response(
        prompt="Test question?",
        system_prompt=None,
    )

    assert len(captured_messages) == 1
    assert captured_messages[0]["role"] == "user"


def test_generate_response_strips_whitespace(monkeypatch):
    def fake_chat(model, messages):
        return SimpleNamespace(
            message=SimpleNamespace(
                content="  AI answer.  \n"
            )
        )

    monkeypatch.setattr(llm_service, "chat", fake_chat)

    result = llm_service.generate_response("What is AI?")

    assert result == "AI answer."



@pytest.mark.parametrize("response_content", ["", "   ", "\n"])
def test_generate_response_rejects_empty_response(
    monkeypatch,
    response_content,
):
    def fake_chat(model, messages):
        return SimpleNamespace(
            message=SimpleNamespace(content=response_content)
        )

    monkeypatch.setattr(llm_service, "chat", fake_chat)

    with pytest.raises(RuntimeError, match="LLM returned an empty response"):
        llm_service.generate_response("What is AI?")

def test_generate_response_rejects_empty_prompt():
    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        llm_service.generate_response("")


def test_generate_response_rejects_whitespace_prompt():
    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        llm_service.generate_response("   ")
