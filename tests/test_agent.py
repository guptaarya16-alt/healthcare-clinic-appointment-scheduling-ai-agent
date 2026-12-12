"""Tests for the generic agent loop, using a scripted fake LLM (no network, fully deterministic)."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import Field

from scheduling_agent.agent import Agent, Tool, ToolInput
from scheduling_agent.llm import LLMReply, Message, ToolCall


class AddInput(ToolInput):
    a: int
    b: int


class TextInput(ToolInput):
    text: str = Field(min_length=1)


class ScriptedLLM:
    """Plays back pre-written replies and records every conversation it was shown."""

    def __init__(self, *replies: LLMReply) -> None:
        self._replies = list(replies)
        self.conversations: list[list[Message]] = []

    def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> LLMReply:
        self.conversations.append(list(messages))
        return self._replies.pop(0)


def call(name: str, **arguments: Any) -> LLMReply:
    return LLMReply(tool_calls=(ToolCall(id=f"id-{name}", name=name, arguments=arguments),))


def answer(text: str) -> LLMReply:
    return LLMReply(content=text)


@pytest.fixture
def saved() -> list[str]:
    return []


@pytest.fixture
def tools(saved: list[str]) -> list[Tool]:
    def add(args: AddInput) -> dict[str, int]:
        return {"sum": args.a + args.b}

    def save(args: TextInput) -> str:
        saved.append(args.text)
        return "saved"

    def lookup(args: TextInput) -> str:
        raise LookupError(f"No record named {args.text}")

    return [
        Tool("add", "Add two integers.", AddInput, add),
        Tool("save", "Save text (a side effect).", TextInput, save, requires_approval=True),
        Tool("lookup", "Find a record.", TextInput, lookup),
    ]


def test_tool_result_is_fed_back_and_final_answer_returned(tools: list[Tool]) -> None:
    llm = ScriptedLLM(call("add", a=2, b=3), answer("The sum is 5."))
    result = Agent(llm, tools, "system").run("What is 2 + 3?")
    assert result.answer == "The sum is 5."
    assert result.stop_reason == "answered"
    assert [(s.tool, s.status, s.output) for s in result.steps] == [("add", "ok", {"sum": 5})]
    tool_message = llm.conversations[-1][-1]
    assert tool_message["role"] == "tool"
    assert json.loads(tool_message["content"]) == {"status": "ok", "output": {"sum": 5}}


def test_unknown_tool_is_reported_to_the_model(tools: list[Tool]) -> None:
    llm = ScriptedLLM(call("delete_everything"), answer("ok"))
    step = Agent(llm, tools, "system").run("q").steps[0]
    assert step.status == "error"
    assert "Unknown tool" in step.output


def test_invalid_arguments_are_rejected_before_the_tool_runs(tools: list[Tool]) -> None:
    llm = ScriptedLLM(call("add", a="two", b=3, extra=1), answer("ok"))
    step = Agent(llm, tools, "system").run("q").steps[0]
    assert step.status == "error"
    assert "a:" in step.output
    assert "extra:" in step.output


def test_side_effect_tool_is_blocked_without_approval(tools: list[Tool], saved: list[str]) -> None:
    llm = ScriptedLLM(call("save", text="hello"), answer("done"))
    step = Agent(llm, tools, "system").run("q").steps[0]
    assert step.status == "rejected"
    assert saved == []


def test_side_effect_tool_runs_after_approval(tools: list[Tool], saved: list[str]) -> None:
    requests: list[tuple[str, dict[str, Any]]] = []

    def approver(tool_name: str, arguments: dict[str, Any]) -> bool:
        requests.append((tool_name, arguments))
        return True

    llm = ScriptedLLM(call("save", text="hello"), answer("done"))
    step = Agent(llm, tools, "system", approver=approver).run("q").steps[0]
    assert step.status == "ok"
    assert saved == ["hello"]
    assert requests == [("save", {"text": "hello"})]


def test_expected_tool_errors_do_not_crash_the_agent(tools: list[Tool]) -> None:
    llm = ScriptedLLM(call("lookup", text="x"), answer("not found"))
    step = Agent(llm, tools, "system").run("q").steps[0]
    assert (step.status, step.output) == ("error", "No record named x")


def test_step_limit_stops_a_looping_model(tools: list[Tool]) -> None:
    llm = ScriptedLLM(*[call("add", a=1, b=1) for _ in range(3)])
    result = Agent(llm, tools, "system", max_steps=3).run("q")
    assert result.stop_reason == "max_steps"
    assert len(result.steps) == 3


def test_configuration_errors_fail_fast(tools: list[Tool]) -> None:
    with pytest.raises(ValueError, match="unique"):
        Agent(ScriptedLLM(), [*tools, tools[0]], "system")
    with pytest.raises(ValueError, match="max_steps"):
        Agent(ScriptedLLM(), tools, "system", max_steps=0)


def test_tool_schema_is_generated_from_the_pydantic_model(tools: list[Tool]) -> None:
    function = tools[0].schema()["function"]
    assert function["name"] == "add"
    assert function["parameters"]["required"] == ["a", "b"]
    assert function["parameters"]["additionalProperties"] is False
