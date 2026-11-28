"""Run explicitly with pytest tests/live_ollama.py and select OLLAMA_MODE."""

import asyncio
import os

import pytest

from src.llm import LlmClient, LlmRequest
from src.types import Message


@pytest.mark.parametrize("mode", [
    (os.getenv("OLLAMA_MODE") or os.getenv("OLLAMA_DEFAULT_MODE", "local")).strip().lower(),
])
def test_ollama_live(mode):
    client = LlmClient(timeout=90, num_retries=0, reasoning_effort="none", max_tokens=32)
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
