"""
A small, framework-free tool-calling agent.

The loop
--------
1. Send the conversation plus the JSON schemas of all tools to the LLM.
2. If the LLM requests tool calls: validate the arguments, run the tools (asking a human first
   for tools that change something), append the results to the conversation, and repeat.
3. If the LLM answers with text, that is the final answer.
4. Stop after ``max_steps`` model turns, so a confused model can never loop forever.

Safety properties
-----------------
* Tools are the only way to read data or act; the LLM never touches data directly.
* Every argument is validated by a Pydantic model before a tool runs.
* Side-effecting tools run only after the approver returns ``True`` (the default denies).
* Expected failures (unknown id, bad input) go back to the model as errors it can react to.
  Unexpected exceptions propagate: hiding a bug would be worse than crashing.
* Every tool call is recorded in ``AgentResult.steps``, so each answer can be audited.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError
from pydantic_core import to_jsonable_python

from .llm import LLM, LLMReply, Message, ToolCall

logger = logging.getLogger(__name__)


class ToolInput(BaseModel):
    """Base class for tool arguments.

    ``extra="forbid"`` rejects arguments a tool does not define, which catches parameters a model
    invented instead of silently ignoring them.
    """

    model_config = ConfigDict(extra="forbid")


@dataclass(frozen=True)
class Tool:
    """A function the agent may call, plus the metadata an LLM needs to use it correctly."""

    name: str
    description: str
    input_model: type[ToolInput]
    handler: Callable[[Any], Any]
    requires_approval: bool = False

    def schema(self) -> dict[str, Any]:
        """Describe the tool in OpenAI "function tool" format; Pydantic generates the schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_model.model_json_schema(),
            },
        }


#: Decides whether a side-effecting tool may run: ``approver(tool_name, arguments) -> bool``.
Approver = Callable[[str, dict[str, Any]], bool]


def deny_all(tool_name: str, arguments: dict[str, Any]) -> bool:
    """Default approver: refuse everything, so nothing changes until a human says yes."""
    return False


StepStatus = Literal["ok", "error", "rejected"]


@dataclass(frozen=True)
class Step:
    """Audit record of one tool call."""

    tool: str
    arguments: dict[str, Any]
    status: StepStatus
    output: Any


@dataclass
class AgentResult:
    """The final answer plus the trace of tool calls that produced it."""

    answer: str
    steps: list[Step] = field(default_factory=list)
    stop_reason: Literal["answered", "max_steps"] = "answered"


class Agent:
    """Runs the tool loop for one question at a time.

    The agent keeps no memory between ``run`` calls; each question starts a fresh conversation.
    That keeps runs independent and easy to test.
    """

    def __init__(
        self,
        llm: LLM,
        tools: list[Tool],
        system_prompt: str,
        approver: Approver = deny_all,
        max_steps: int = 8,
    ) -> None:
        """Create an agent.

        Raises:
            ValueError: duplicate tool names or ``max_steps`` < 1 (configuration bugs).
        """
        names = [tool.name for tool in tools]
        if len(names) != len(set(names)):
            raise ValueError(f"Tool names must be unique: {names}")
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        self._llm = llm
        self._tools = {tool.name: tool for tool in tools}
        self._schemas = [tool.schema() for tool in tools]  # built once, reused every turn
        self._system_prompt = system_prompt
        self._approver = approver
        self._max_steps = max_steps

    def run(self, question: str) -> AgentResult:
        """Answer one question, calling tools as the LLM requests."""
        messages: list[Message] = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": question},
        ]
        steps: list[Step] = []
        for turn in range(1, self._max_steps + 1):
            reply = self._llm.complete(messages, self._schemas)
            if not reply.tool_calls:
                return AgentResult(answer=(reply.content or "").strip(), steps=steps)
            messages.append(_assistant_message(reply))
            for call in reply.tool_calls:
                step = self._execute(call)
                # Log the tool name and status only: arguments may contain sensitive values.
                logger.info("turn %d: %s -> %s", turn, step.tool, step.status)
                steps.append(step)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps({"status": step.status, "output": step.output}),
                    }
                )
        return AgentResult(
            answer=f"Stopped after {self._max_steps} model turns without a final answer.",
            steps=steps,
            stop_reason="max_steps",
        )

    def _execute(self, call: ToolCall) -> Step:
        """Validate, approve and run one tool call. Never raises for expected problems."""
        tool = self._tools.get(call.name)
        if tool is None:
            known = ", ".join(sorted(self._tools))
            return Step(call.name, call.arguments, "error", f"Unknown tool. Available: {known}")
        try:
            args = tool.input_model.model_validate(call.arguments)
        except ValidationError as exc:
            return Step(call.name, call.arguments, "error", f"Invalid arguments: {_describe(exc)}")
        arguments = args.model_dump(mode="json")
        if tool.requires_approval and not self._approver(tool.name, arguments):
            message = "Not executed: a human reviewer did not approve this action."
            return Step(tool.name, arguments, "rejected", message)
        try:
            output = tool.handler(args)
        except (LookupError, ValueError) as exc:  # expected, user-facing failures
            return Step(tool.name, arguments, "error", str(exc))
        return Step(tool.name, arguments, "ok", to_jsonable_python(output))


def _assistant_message(reply: LLMReply) -> Message:
    """Re-create the assistant turn in OpenAI format; the API requires it before tool results."""
    return {
        "role": "assistant",
        "content": reply.content,
        "tool_calls": [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
            }
            for call in reply.tool_calls
        ],
    }


def _describe(exc: ValidationError) -> str:
    """Turn a Pydantic error into one short line the model can act on."""
    parts = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error["loc"]) or "input"
        parts.append(f"{location}: {error['msg']}")
    return "; ".join(parts)
