"""Run explicitly with pytest tests/live_ollama.py -k local (or -k remote)."""

import asyncio

import pytest

from src.llm import LlmClient, LlmRequest
from src.types import Message


@pytest.mark.parametrize("mode", ["local", "remote"])
def test_ollama_live(mode, monkeypatch):
    monkeypatch.setenv("OLLAMA_MODE", mode)
    client = LlmClient(timeout=90 if mode == "local" else 30, num_retries=0)
    request = LlmRequest(contents=[Message(
        role="user",
        content="Reply with the single word hello.",
    )])

    response = asyncio.run(client.generate(request))

    assert response.error_message is None, f"Ollama {mode}: {response.error_message}"
    assert any(
        isinstance(item, Message) and item.role == "assistant" and item.content.strip()
        for item in response.content
    ), f"Ollama {mode} returned no assistant text"
