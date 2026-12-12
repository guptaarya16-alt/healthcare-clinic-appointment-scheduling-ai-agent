"""
Command-line interface: ``scheduling-agent ask "..."`` and ``scheduling-agent demo``.

This module wires everything together (data -> tools -> LLM -> agent) and prints the result with
its step trace, so you can see exactly which tools the agent used to reach an answer.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

from .agent import Agent, AgentResult, Approver, deny_all
from .data import load_store
from .llm import LLM, OpenAIChat
from .planner import OfflinePlanner
from .scheduling import fmt_dt
from .tools import SYSTEM_PROMPT, build_tools

PROG = "scheduling-agent"
DESCRIPTION = "Clinic appointment scheduling agent (synthetic data)."
DEMO_QUESTIONS = [
    "Find the earliest follow-up appointment with dermatology.",
    "Can patient PT-1042 see PRV-01 for a follow-up on 2026-12-15 at 09:00?",
    "Book patient PT-1077 with PRV-02 for a follow-up on 2026-12-15 at 10:30.",
]
# src/scheduling_agent/cli.py -> parents[2] is the repository root.
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def build_agent(
    llm: LLM,
    approver: Approver = deny_all,
    data_dir: Path = DEFAULT_DATA_DIR,
    outbox: Path = Path("outbox"),
    max_steps: int = 8,
) -> Agent:
    """Assemble an agent over the sample data. Also used by the tests.

    The clinic's fixed "now" is added to the system prompt, so a real LLM knows which day
    "today" and "tomorrow" mean without reading the computer clock.
    """
    store = load_store(data_dir)
    clinic = store.clinic
    prompt = f"{SYSTEM_PROMPT}\nClinic: {clinic.clinic_name}. Current time: {fmt_dt(clinic.now)}."
    return Agent(llm, build_tools(store, outbox), prompt, approver=approver, max_steps=max_steps)


def make_llm(kind: str) -> LLM:
    """Return the offline planner, or the OpenAI adapter when a key is configured."""
    if kind == "openai":
        if not os.environ.get("OPENAI_API_KEY"):
            raise SystemExit("OPENAI_API_KEY is not set. Use --llm offline or set the variable.")
        return OpenAIChat()
    return OfflinePlanner()


def make_approver(auto_approve: bool) -> Approver:
    """Choose how actions get approved: flag, interactive prompt, or (no terminal) deny."""
    if auto_approve:
        return lambda tool_name, arguments: True
    if not sys.stdin.isatty():
        return deny_all

    def ask_human(tool_name: str, arguments: dict[str, Any]) -> bool:
        print(f"\nApproval needed: {tool_name} {json.dumps(arguments)}")
        return input("Approve? [y/N] ").strip().lower() in {"y", "yes"}

    return ask_human


def print_result(question: str, result: AgentResult) -> None:
    """Print the question, every tool call with its status, and the final answer."""
    print(f"\nQuestion: {question}")
    for number, step in enumerate(result.steps, start=1):
        print(f"  step {number}: {step.tool}({json.dumps(step.arguments)}) -> {step.status}")
    print(f"\n{result.answer}\n")


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``scheduling-agent`` command. Returns the process exit code."""
    parser = argparse.ArgumentParser(prog=PROG, description=DESCRIPTION)
    parser.add_argument("--llm", choices=["offline", "openai"], default="offline")
    parser.add_argument("--approve", action="store_true", help="approve actions without asking")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--outbox", type=Path, default=Path("outbox"))
    parser.add_argument("--verbose", action="store_true", help="log each agent step")
    commands = parser.add_subparsers(dest="command", required=True)
    ask = commands.add_parser("ask", help="ask one question")
    ask.add_argument("question")
    commands.add_parser("demo", help="run the built-in demo questions")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    agent = build_agent(make_llm(args.llm), make_approver(args.approve), args.data_dir, args.outbox)
    questions = [args.question] if args.command == "ask" else DEMO_QUESTIONS
    for question in questions:
        print_result(question, agent.run(question))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
