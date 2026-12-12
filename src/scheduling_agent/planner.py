"""
Offline planner: deterministic keyword rules that imitate an LLM choosing tools.

It lets the project run end to end without an API key. On every turn it reads the question and
what the tools have returned so far, then either requests the next tool call or writes the final
answer from tool outputs. Answers are filled-in templates, so every time and id comes from a tool.

Supported intents (checked in this order):

* book     - "book" + PT id + PRV id + date + time -> check_booking, then book_appointment only if
             the check found no violations
* check    - "can/could/check" + PT id + PRV id + date + time -> check_booking
* schedule - "schedule/calendar/availability" + PRV id + date -> get_provider_schedule
* find     - "earliest/first/next available/find/soonest" + specialty or PRV id
             -> find_available_slots
* list     - "list/providers/doctors/who" -> list_providers
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .llm import Observation, RuleBasedLLM

PROVIDER_ID = re.compile(r"\bPRV-\d{2}\b", re.IGNORECASE)
PATIENT_ID = re.compile(r"\bPT-\d{4}\b", re.IGNORECASE)
DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
TIME = re.compile(r"\b(\d{1,2}):(\d{2})\b")
BOOK_WORDS = re.compile(r"\bbook\b", re.IGNORECASE)
CHECK_WORDS = re.compile(r"\b(can|could|check)\b", re.IGNORECASE)
SCHEDULE_WORDS = re.compile(r"\b(schedule|calendar|availability)\b", re.IGNORECASE)
FIND_WORDS = re.compile(r"\b(earliest|first|next available|find|soonest)\b", re.IGNORECASE)
LIST_WORDS = re.compile(r"\b(list|providers?|doctors?|who)\b", re.IGNORECASE)

SPECIALTY_WORDS = [
    (re.compile(r"\bdermatolog", re.IGNORECASE), "dermatology"),
    (re.compile(r"\bcardiolog", re.IGNORECASE), "cardiology"),
    (re.compile(r"\bpa?ediatric", re.IGNORECASE), "pediatrics"),
    (re.compile(r"\bfamily\b|\bgeneral practi", re.IGNORECASE), "family_medicine"),
]
VISIT_WORDS = [
    (re.compile(r"\bfollow[- ]?up\b", re.IGNORECASE), "follow_up"),
    (re.compile(r"\bnew[- ]patient\b", re.IGNORECASE), "new_patient"),
    (re.compile(r"\bprocedures?\b", re.IGNORECASE), "procedure"),
    (re.compile(r"\btele-?health\b|\bvideo visit\b", re.IGNORECASE), "telehealth"),
]
DEFAULT_VISIT_TYPE = "follow_up"  # the most common request at a front desk
BOOKING_NOTE = "Booked by the scheduling agent after a clean booking check."

HELP = (
    "I can find the earliest slots ('Find the earliest follow-up appointment with dermatology'), "
    "show a provider's day ('Show the schedule of PRV-02 on 2026-12-15'), check a booking "
    "('Can patient PT-1042 see PRV-01 for a follow-up on 2026-12-15 at 09:00?') and book an "
    "appointment after human approval ('Book patient PT-1077 with PRV-02 for a follow-up on "
    "2026-12-15 at 10:30')."
)

Decision = tuple[str, dict[str, Any]] | str


@dataclass(frozen=True)
class Request:
    """The ids, date, time and words the planner found in a question (``None`` = not found)."""

    provider_id: str | None
    patient_id: str | None
    date: str | None
    time: str | None
    specialty: str | None
    visit_type: str | None


def parse(question: str) -> Request:
    """Extract the first provider id, patient id, date (YYYY-MM-DD) and time (H:MM or HH:MM)."""
    provider = PROVIDER_ID.search(question)
    patient = PATIENT_ID.search(question)
    day = DATE.search(question)
    clock = TIME.search(question)
    return Request(
        provider_id=provider.group().upper() if provider else None,
        patient_id=patient.group().upper() if patient else None,
        date=day.group() if day else None,
        time=f"{int(clock.group(1)):02d}:{clock.group(2)}" if clock else None,
        specialty=next((name for word, name in SPECIALTY_WORDS if word.search(question)), None),
        visit_type=next((name for word, name in VISIT_WORDS if word.search(question)), None),
    )


class OfflinePlanner(RuleBasedLLM):
    """Keyword-based planner for the clinic scheduling domain."""

    def next_step(self, question: str, history: list[Observation]) -> Decision:
        request = parse(question)
        if BOOK_WORDS.search(question) and request.patient_id:
            return _booking_flow(request, history, book=True)
        if CHECK_WORDS.search(question) and request.patient_id:
            return _booking_flow(request, history, book=False)
        if SCHEDULE_WORDS.search(question) and request.provider_id and request.date:
            return _schedule_flow(request, history)
        if FIND_WORDS.search(question) and (request.provider_id or request.specialty):
            return _find_flow(request, history)
        if LIST_WORDS.search(question):
            return _list_flow(request, history)
        return HELP


def _booking_flow(request: Request, history: list[Observation], book: bool) -> Decision:
    """Check the requested slot; when booking, book it only if the check found no violations."""
    needed = [
        ("a provider id (PRV-##)", request.provider_id),
        ("a date (YYYY-MM-DD)", request.date),
        ("a time (HH:MM)", request.time),
    ]
    missing = [label for label, value in needed if value is None]
    if missing:
        return f"To check or book an appointment I also need {', '.join(missing)}."
    arguments = {
        "provider_id": request.provider_id,
        "patient_id": request.patient_id,
        "visit_type": request.visit_type or DEFAULT_VISIT_TYPE,
        "start": f"{request.date}T{request.time}",
    }
    check = _find(history, "check_booking")
    if check is None:
        return "check_booking", arguments
    booking = _find(history, "book_appointment")
    if book and booking is None and check.status == "ok" and check.output["bookable"]:
        return "book_appointment", {**arguments, "note": BOOKING_NOTE}
    return _booking_answer(check, booking, book)


def _booking_answer(check: Observation, booking: Observation | None, book: bool) -> str:
    if check.status != "ok":
        return f"Could not check the booking: {check.output}"
    out = check.output
    head = f"{out['patient_id']} with {out['provider_id']}, {out['visit_type']} on {out['time']}"
    if not out["bookable"]:
        violations = out["violations"]
        lines = [f"{head}: NOT bookable ({len(violations)} reason(s)):"]
        lines += [f"  - [{v['code']}] {v['message']}" for v in violations]
        if book:
            lines.append("Nothing was booked.")
        return "\n".join(lines)
    lines = [f"{head}: bookable - no conflicts found."]
    if booking is not None and booking.status == "ok":
        result = booking.output
        lines.append(f"Booked {result['appointment_id']} (saved to {result['saved_to']}).")
    elif booking is not None and booking.status == "rejected":
        lines.append("Booking was NOT done: it needs human approval.")
    elif booking is not None:
        lines.append(f"Booking failed: {booking.output}")
    return "\n".join(lines)


def _find_flow(request: Request, history: list[Observation]) -> Decision:
    search = _find(history, "find_available_slots")
    if search is None:
        arguments: dict[str, Any] = {"visit_type": request.visit_type or DEFAULT_VISIT_TYPE}
        if request.provider_id:
            arguments["provider_id"] = request.provider_id
        else:
            arguments["specialty"] = request.specialty
        if request.date:
            arguments["from_date"] = request.date
        return "find_available_slots", arguments
    if search.status != "ok":
        return f"Could not search for slots: {search.output}"
    out = search.output
    what = f"{out['visit_type']} slots ({out['duration_minutes']} min) for {out['searched']}"
    period = f"{out['from_date']} to {out['to_date']}"
    if not out["slots"]:
        return f"No free {what} between {period}."
    lines = [f"Earliest {what}, {period}:"]
    for number, slot in enumerate(out["slots"], start=1):
        lines.append(
            f"  {number}. {slot['weekday']} {slot['date']} {slot['time']} - "
            f"{slot['provider_name']} ({slot['provider_id']})"
        )
    lines.append(f"Providers searched: {', '.join(out['providers_searched'])}.")
    return "\n".join(lines)


def _schedule_flow(request: Request, history: list[Observation]) -> Decision:
    schedule = _find(history, "get_provider_schedule")
    if schedule is None:
        return "get_provider_schedule", {"provider_id": request.provider_id, "date": request.date}
    if schedule.status != "ok":
        return f"Could not load the schedule: {schedule.output}"
    out = schedule.output
    booked = [f"{a['time']} {a['visit_type']} ({a['appointment_id']})" for a in out["appointments"]]
    away = [f"{t['from']} to {t['to']} ({t['reason']})" for t in out["time_off"]]
    return "\n".join(
        [
            f"{out['provider_name']} ({out['provider_id']}, {out['specialty']}) "
            f"on {out['weekday']} {out['date']}:",
            f"  Working hours: {', '.join(out['working_hours']) or 'not working'}",
            f"  Booked: {', '.join(booked) or 'none'}",
            f"  Time off: {', '.join(away) or 'none'}",
            f"  Free: {', '.join(out['free']) or 'none'}",
        ]
    )


def _list_flow(request: Request, history: list[Observation]) -> Decision:
    providers = _find(history, "list_providers")
    if providers is None:
        arguments = {"specialty": request.specialty} if request.specialty else {}
        return "list_providers", arguments
    if providers.status != "ok":
        return f"Could not list providers: {providers.output}"
    lines = [f"{len(providers.output)} provider(s):"]
    for p in providers.output:
        visits = ", ".join(p["visit_types"])
        lines.append(f"  {p['provider_id']} {p['display_name']} - {p['specialty']} ({visits})")
    return "\n".join(lines)


def _find(history: list[Observation], tool: str) -> Observation | None:
    """Return the latest observation of ``tool``."""
    for obs in reversed(history):
        if obs.tool == tool:
            return obs
    return None
