# *****************************************************************************
# LLM communication layer for the agent framework.
# *****************************************************************************

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Type, Union

from dotenv import load_dotenv
from litellm import acompletion
from pydantic import BaseModel, Field

from src.tools.base import BaseTool
from src.types import ContentItem, Message, ToolCall, ToolResult
from workbench_core.ollama import normalize_ollama_host

load_dotenv(override=True)


# -----------------------------------------------------------------------------
# LLMRequest Implementation
# -----------------------------------------------------------------------------

class LlmRequest(BaseModel):
    """
    Request object for LLM calls.
    """
    model_config = {"arbitrary_types_allowed": True}

    instructions: List[str] = Field(default_factory=list)
    contents: List[ContentItem] = Field(default_factory=list)
    tools: List[BaseTool] = Field(default_factory=list)
    tool_choice: Optional[str] = None
    model_id: Optional[str] = None

    def append_instructions(self, text: str) -> None:
        """Append a single instruction string to the instructions list."""
        self.instructions.append(text)


# -----------------------------------------------------------------------------
# Build Messages Function
# -----------------------------------------------------------------------------

def build_messages(request: LlmRequest) -> List[dict]:
    """
    Convert LlmRequest to API message format.
    """
    messages = []

    for instruction in request.instructions:
        messages.append({"role": "system", "content": instruction})

    for item in request.contents:
        if isinstance(item, Message):
            messages.append({"role": item.role, "content": item.content})

        elif isinstance(item, ToolCall):
            tool_call_dict = {
                "id": item.tool_call_id,
                "type": "function",
                "function": {
                    "name": item.name,
                    "arguments": json.dumps(item.arguments),
                },
            }
            if messages and messages[-1]["role"] == "assistant":
                messages[-1].setdefault("tool_calls",
                                        []).append(tool_call_dict)
            else:
                messages.append({
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [tool_call_dict],
                })

        elif isinstance(item, ToolResult):
            messages.append({
                "role": "tool",
                "tool_call_id": item.tool_call_id,
                "content": str(item.content[0]) if item.content else "",
            })

    return messages


# -----------------------------------------------------------------------------
# LLMResponse Implementation
# -----------------------------------------------------------------------------

class LlmResponse(BaseModel):
    """Response object from LLM calls."""
    content: List[ContentItem] = Field(default_factory=list)
    error_message: Optional[str] = None
    usage_metadata: Dict[str, Any] = Field(default_factory=dict)


# -----------------------------------------------------------------------------
# LLM Client Implementation
# -----------------------------------------------------------------------------

class LlmClient:
    """Client for LLM API calls using LiteLLM."""

    def __init__(self, model: str | None = None, **config):
        mode = os.getenv("OLLAMA_MODE", 'local')
        if model is None or model.startswith(("ollama/", "ollama_chat/")):

            mode = (mode or os.getenv("OLLAMA_DEFAULT_MODE",
                                      "local")).strip().lower()
            if mode not in ("local", "remote"):
                raise ValueError("OLLAMA_MODE must be 'local' or 'remote'")

            model_var = f"OLLAMA_{mode.upper()}_MODEL"
            model = model or os.getenv(model_var)
            if not model and mode == "remote":
                model = os.getenv("OLLAMA_DEFAULT_MODEL")
            if not model:
                raise ValueError(f"Set {model_var} or pass "
                                 f"model=... for Ollama {mode} mode")

            model = model.removeprefix("ollama_chat/").removeprefix("ollama/")
            model = f"ollama_chat/{model}"
            if "api_base" not in config:
                host = (
                    os.getenv("OLLAMA_HOST") or "http://127.0.0.1:11434"
                    if mode == "local"
                    else os.getenv("OLLAMA_NETWORK_HOST")
                )
                if not host:
                    raise ValueError("Set OLLAMA_NETWORK_HOST")
                config["api_base"] = normalize_ollama_host(host)

        self.model = model
        self.config = config

    async def generate(self, request: LlmRequest) -> LlmResponse:
        """Generate a response from the LLM."""
        try:
            messages = build_messages(request)
            tools = [t.tool_definition
                     for t in request.tools] if request.tools else None

            response = await acompletion(
                model=self.model,
                messages=messages,
                tools=tools,
                **({"tool_choice": request.tool_choice}
                   if request.tool_choice else {}),
                **self.config,
            )

            return self._parse_response(response)
        except Exception as e:
            return LlmResponse(error_message=str(e))

    async def ask(
        self,
        prompt: str,
        response_format: Optional[Type[BaseModel]] = None,
    ) -> Union[str, BaseModel]:
        """
        Convenience method for one-shot prompts with optional
        structured output.
        """
        if response_format is not None:
            schema_text = json.dumps(response_format.model_json_schema())
            instruction = (
                f"{prompt}\n\nRespond ONLY with valid JSON matching"
                f" this schema:\n{schema_text}"
            )
        else:
            instruction = prompt

        request = LlmRequest(
            model_id=self.model,
            instructions=[instruction],
            contents=[Message(role="user", content="Please respond.")],
        )
        response = await self.generate(request)

        text = ""
        for item in response.content:
            if isinstance(item, Message):
                text = item.content
                break

        if response_format is None:
            return text

        cleaned = text.strip()
        if cleaned.startswith("```"):
            if "\n" in cleaned:
                cleaned = cleaned.split("\n", 1)[1]
            else:
                cleaned = cleaned[3:]

            if cleaned.endswith("```"):
                cleaned = cleaned.rsplit("```", 1)[0]

            if cleaned.startswith("json"):
                cleaned = cleaned[4:].lstrip()

        return response_format.model_validate_json(cleaned.strip())

    # -------------------------------------------------------------------------
    # Build messages for the LLM request
    # -------------------------------------------------------------------------

    def _build_messages(self, request: LlmRequest) -> List[dict]:
        """
        Backwards-compatible thin wrapper around module-level build_messages.
        """
        return build_messages(request)

    # -------------------------------------------------------------------------
    # Parse API response into LlmResponse
    # -------------------------------------------------------------------------

    def _parse_response(self, response) -> LlmResponse:
        """
        Convert API response to LlmResponse.
        """
        # Initialize choice and content items list from the API response
        choice = response.choices[0]
        content_items = []

        # Add the main message content to the content items
        if choice.message.content:
            content_items.append(Message(
                role="assistant",
                content=choice.message.content,
            ))

        # Add tool call messages to the content items
        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                content_items.append(ToolCall(
                    tool_call_id=tc.id,
                    name=tc.function.name,
                    arguments=json.loads(tc.function.arguments),
                ))

        # Build response object and return and add any additional
        # content items from the response if needed
        return LlmResponse(
            content=content_items,
            usage_metadata={
                "input_tokens": response.usage.prompt_tokens,
                "output_tokens": response.usage.completion_tokens,
            },
        )

# -----------------------------------------------------------------------------
# End of File
# -----------------------------------------------------------------------------
