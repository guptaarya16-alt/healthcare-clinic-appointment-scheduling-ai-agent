"""Tests for the LLM adapters: OpenAI response parsing (with a fake client) and the offline base."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from scheduling_agent.llm import (
    LLMReply,
    Observation,
    OpenAIChat,
    RuleBasedLLM,
    observations,
    parse_arguments,
)


class FakeOpenAI:
    """Mimics the small part of the OpenAI client that the adapter uses."""

    def __init__(self, message: SimpleNamespace) -> None:
        self.requests: list[dict[str, Any]] = []
        self._message = message
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> SimpleNamespace:
        self.requests.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=self._message)])


def fake_tool_call(call_id: str, name: str, arguments: str) -> SimpleNamespace:
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=arguments))


def test_openai_tool_calls_are_parsed() -> None:
    message = SimpleNamespace(content=None, tool_calls=[fake_tool_call("c1", "add", '{"a": 1}')])
    client = FakeOpenAI(message)
    reply = OpenAIChat(model="test-model", client=client).complete(
        [{"role": "user", "content": "hi"}], [{"type": "function"}]
    )
    assert reply.tool_calls[0].name == "add"
    assert reply.tool_calls[0].arguments == {"a": 1}
    assert client.requests[0]["model"] == "test-model"
    assert client.requests[0]["tools"] == [{"type": "function"}]


def test_openai_text_answer() -> None:
    client = FakeOpenAI(SimpleNamespace(content="Final answer", tool_calls=None))
    assert OpenAIChat(model="m", client=client).complete([], []) == LLMReply("Final answer")


def test_model_name_comes_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_MODEL", "env-model")
    assert OpenAIChat(client=object()).model == "env-model"


def test_malformed_arguments_are_wrapped_not_raised() -> None:
    assert parse_arguments('{"a": 1') == {"_invalid_json": '{"a": 1'}
    assert parse_arguments("[1, 2]") == {"_invalid_json": "[1, 2]"}
    assert parse_arguments(None) == {}


class EchoPlanner(RuleBasedLLM):
    """Smallest possible offline planner: call 'echo' once, then answer."""

    def next_step(self, question: str, history: list[Observation]) -> tuple[str, Any] | str:
        if not history:
            return "echo", {"text": question}
        return f"echo said {history[0].output}"


def test_rule_based_llm_round_trip() -> None:
    planner = EchoPlanner()
    messages: list[dict[str, Any]] = [{"role": "user", "content": "hello"}]
    call = planner.complete(messages, []).tool_calls[0]
    assert (call.name, call.arguments) == ("echo", {"text": "hello"})
    function = {"name": call.name, "arguments": json.dumps(call.arguments)}
    messages.append(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": call.id, "type": "function", "function": function}],
        }
    )
    result = json.dumps({"status": "ok", "output": "hello"})
    messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    assert observations(messages) == [Observation("echo", {"text": "hello"}, "ok", "hello")]
    assert planner.complete(messages, []).content == "echo said hello"
