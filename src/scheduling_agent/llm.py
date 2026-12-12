"""
Language-model adapters used by the agent.

Purpose
-------
The agent loop (``agent.py``) needs "something that reads the conversation and decides the next
step". This module defines that contract - the ``LLM`` protocol - and two implementations:

* ``OpenAIChat``   - a real model via the OpenAI Chat Completions API (optional ``[llm]`` extra).
* ``RuleBasedLLM`` - an offline, deterministic base class. Each project subclasses it with simple
  keyword rules, so demos and tests run without an API key, network access or cost.

Why a protocol?
---------------
The agent depends only on ``LLM.complete()``. Swapping OpenAI for another provider, the offline
planner or a test double needs no change to the agent. This is the dependency-inversion
principle: high-level policy (the loop) depends on an abstraction, not on a vendor SDK.
"""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Protocol

#: One chat message in OpenAI format, e.g. ``{"role": "user", "content": "..."}``.
Message = dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    """The model's request to run one tool with JSON arguments."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class LLMReply:
    """One model turn: tool calls to execute, or - when there are none - the final answer."""

    content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()


class LLM(Protocol):
    """Anything that can choose the next step of a conversation."""

    def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> LLMReply:
        """Return the next assistant turn for ``messages`` given the available ``tools``."""
        ...


class OpenAIChat:
    """Adapter for the OpenAI Chat Completions API with tool (function) calling.

    Security: the OpenAI SDK reads the key from the ``OPENAI_API_KEY`` environment variable, so
    the key never appears in code, command-line arguments or logs. ``OPENAI_BASE_URL`` points the
    SDK at any OpenAI-compatible endpoint (for example an Azure OpenAI v1 endpoint).
    """

    DEFAULT_MODEL = "gpt-4.1-mini"

    def __init__(
        self, model: str | None = None, client: Any | None = None, timeout_s: float = 30.0
    ) -> None:
        """Create the adapter.

        Args:
            model: Model name. Defaults to ``$OPENAI_MODEL``, then ``DEFAULT_MODEL``.
            client: A ready-made client. Tests inject a fake here; ``None`` builds a real one.
            timeout_s: Per-request timeout, so a slow API cannot hang the agent.

        Raises:
            RuntimeError: the optional ``openai`` package is not installed.
        """
        if client is None:
            try:
                from openai import OpenAI  # lazy import: offline mode must not need the SDK
            except ImportError as exc:
                raise RuntimeError(
                    'OpenAI mode needs the optional extra: pip install -e ".[llm]"'
                ) from exc
            # max_retries: the SDK retries rate limits (429) and 5xx errors with backoff.
            client = OpenAI(timeout=timeout_s, max_retries=2)
        self._client = client
        self.model = model or os.environ.get("OPENAI_MODEL") or self.DEFAULT_MODEL

    def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> LLMReply:
        """Send the conversation to the API and convert the response into an ``LLMReply``."""
        response = self._client.chat.completions.create(
            model=self.model, messages=messages, tools=tools
        )
        message = response.choices[0].message
        calls = tuple(
            ToolCall(
                id=call.id,
                name=call.function.name,
                arguments=parse_arguments(call.function.arguments),
            )
            for call in message.tool_calls or []
        )
        return LLMReply(content=message.content, tool_calls=calls)


def parse_arguments(raw: str | None) -> dict[str, Any]:
    """Decode a tool call's JSON arguments without ever raising.

    Models occasionally produce malformed JSON. The raw text is then wrapped in an
    ``_invalid_json`` field; every tool input model rejects unknown fields, so the agent sends a
    validation error back to the model, which can correct itself on the next turn.
    """
    try:
        value = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {"_invalid_json": raw}
    return value if isinstance(value, dict) else {"_invalid_json": raw}


@dataclass(frozen=True)
class Observation:
    """A tool call and its result, reconstructed from the conversation history."""

    tool: str
    arguments: dict[str, Any]
    status: str
    output: Any


class RuleBasedLLM(ABC):
    """Offline, deterministic stand-in for an LLM.

    Subclasses implement ``next_step`` with plain keyword rules. Because this class speaks the
    same message format as a real model, the agent cannot tell the difference: the same loop,
    tools, validation and approval gate run in offline demos, tests and LLM mode.
    """

    def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> LLMReply:
        """Ask ``next_step`` for a decision and wrap it in an ``LLMReply``."""
        question = next(m["content"] for m in messages if m["role"] == "user")
        history = observations(messages)
        decision = self.next_step(question, history)
        if isinstance(decision, str):
            return LLMReply(content=decision)
        name, arguments = decision
        call = ToolCall(id=f"call_{len(history) + 1}", name=name, arguments=arguments)
        return LLMReply(tool_calls=(call,))

    @abstractmethod
    def next_step(
        self, question: str, history: list[Observation]
    ) -> tuple[str, dict[str, Any]] | str:
        """Return the next tool call as ``(tool_name, arguments)``, or the final answer text."""


def observations(messages: list[Message]) -> list[Observation]:
    """Pair every tool result in ``messages`` with the tool call that requested it.

    Assistant messages carry ``tool_calls`` (with ids); tool messages carry the matching
    ``tool_call_id`` and a JSON payload ``{"status": ..., "output": ...}`` written by the agent.
    """
    requested: dict[str, tuple[str, dict[str, Any]]] = {}
    result: list[Observation] = []
    for message in messages:
        if message["role"] == "assistant":
            for call in message.get("tool_calls") or []:
                function = call["function"]
                requested[call["id"]] = (function["name"], json.loads(function["arguments"]))
        elif message["role"] == "tool":
            name, arguments = requested[message["tool_call_id"]]
            payload = json.loads(message["content"])
            result.append(Observation(name, arguments, payload["status"], payload["output"]))
    return result
