"""End-to-end tests: offline planner + real tools + agent loop + CLI, over the sample data."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from scheduling_agent.agent import AgentResult
from scheduling_agent.cli import DEMO_QUESTIONS, build_agent, main
from scheduling_agent.planner import OfflinePlanner, parse

FIND_QUESTION, CHECK_QUESTION, BOOK_QUESTION = DEMO_QUESTIONS


def run(question: str, outbox: Path, approve: bool = False) -> AgentResult:
    agent = build_agent(OfflinePlanner(), approver=lambda name, args: approve, outbox=outbox)
    return agent.run(question)


def test_planner_parses_ids_dates_times_and_words() -> None:
    request = parse("book pt-1077 with prv-02 for a new patient visit on 2026-12-15 at 9:30")
    assert (request.patient_id, request.provider_id) == ("PT-1077", "PRV-02")
    assert (request.date, request.time, request.visit_type) == (
        "2026-12-15",
        "09:30",
        "new_patient",
    )
    assert parse("Earliest slot with a dermatologist").specialty == "dermatology"


def test_earliest_dermatology_follow_up(tmp_path: Path) -> None:
    result = run(FIND_QUESTION, tmp_path)
    assert [step.tool for step in result.steps] == ["find_available_slots"]
    assert "1. Monday 2026-12-14 14:00-14:30 - Dr. Priya Raman (PRV-02)" in result.answer
    assert "Providers searched: PRV-02, PRV-03." in result.answer


def test_patient_double_booking_is_explained(tmp_path: Path) -> None:
    result = run(CHECK_QUESTION, tmp_path)
    assert [(s.tool, s.status) for s in result.steps] == [("check_booking", "ok")]
    assert "NOT bookable (1 reason(s))" in result.answer
    assert "[patient_conflict]" in result.answer


def test_booking_is_blocked_without_approval(tmp_path: Path) -> None:
    result = run(BOOK_QUESTION, tmp_path, approve=False)
    assert [(s.tool, s.status) for s in result.steps] == [
        ("check_booking", "ok"),
        ("book_appointment", "rejected"),
    ]
    assert "needs human approval" in result.answer
    assert not list(tmp_path.glob("booking-*.json"))


def test_booking_with_approval_writes_the_outbox_file(tmp_path: Path) -> None:
    result = run(BOOK_QUESTION, tmp_path, approve=True)
    assert result.steps[-1].status == "ok"
    assert "Booked APT-5036" in result.answer
    assert (tmp_path / "booking-APT-5036.json").exists()


def test_unbookable_request_is_never_sent_for_approval(tmp_path: Path) -> None:
    question = "Book patient PT-1077 with PRV-04 for a procedure on 2026-12-19 at 12:15."
    result = run(question, tmp_path, approve=True)
    assert [step.tool for step in result.steps] == ["check_booking"]
    assert "[visit_type_not_offered]" in result.answer
    assert "[outside_working_hours]" in result.answer
    assert "Nothing was booked." in result.answer


def test_provider_schedule_question(tmp_path: Path) -> None:
    result = run("Show the schedule of PRV-03 on 2026-12-15", tmp_path)
    assert result.steps[0].tool == "get_provider_schedule"
    assert "Time off: 2026-12-14 00:00 to 2026-12-17 00:00 (conference)" in result.answer
    assert "Free: none" in result.answer


def test_list_providers_question(tmp_path: Path) -> None:
    result = run("Which doctors work in cardiology?", tmp_path)
    assert result.steps[0].arguments == {"specialty": "cardiology"}
    assert "PRV-05 Dr. Daniel Osei - cardiology" in result.answer


def test_pediatric_procedure_search_reports_the_tool_error(tmp_path: Path) -> None:
    result = run("Find the earliest procedure in pediatrics", tmp_path)
    assert result.steps[0].status == "error"
    assert "not offered by pediatrics" in result.answer


def test_missing_details_are_requested_not_guessed(tmp_path: Path) -> None:
    result = run("Can patient PT-1042 see PRV-01 tomorrow?", tmp_path)
    assert result.steps == []
    assert "a date (YYYY-MM-DD), a time (HH:MM)" in result.answer


def test_unrecognised_question_gets_help_without_tool_calls(tmp_path: Path) -> None:
    result = run("Tell me a joke", tmp_path)
    assert result.steps == []
    assert result.answer.startswith("I can find the earliest slots")


@pytest.fixture
def no_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate a non-interactive run so approvals are denied instead of prompting."""
    monkeypatch.setattr("sys.stdin", io.StringIO())


@pytest.mark.usefixtures("no_terminal")
def test_cli_ask_prints_trace_and_answer(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    assert main(["--outbox", str(tmp_path), "ask", CHECK_QUESTION]) == 0
    out = capsys.readouterr().out
    assert "step 1: check_booking" in out
    assert "patient_conflict" in out


@pytest.mark.usefixtures("no_terminal")
def test_cli_demo_runs_every_question(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    assert main(["--outbox", str(tmp_path), "demo"]) == 0
    out = capsys.readouterr().out
    assert out.count("Question:") == 3
    assert "-> rejected" in out
    assert not list(tmp_path.iterdir())


def test_cli_openai_mode_requires_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="OPENAI_API_KEY"):
        main(["--llm", "openai", "ask", "hi"])
