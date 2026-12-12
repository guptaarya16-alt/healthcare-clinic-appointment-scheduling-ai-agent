"""Tests for data loading, tool input validation and the agent tools."""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from scheduling_agent.agent import Tool
from scheduling_agent.data import ScheduleStore, read_csv
from scheduling_agent.models import Appointment, ClinicConfig, Specialty, VisitType
from scheduling_agent.tools import (
    BookingInput,
    BookInput,
    FindSlotsInput,
    ListProvidersInput,
    ScheduleInput,
    build_tools,
)


@pytest.fixture
def tools(sample_store: ScheduleStore, tmp_path: Path) -> dict[str, Tool]:
    return {tool.name: tool for tool in build_tools(sample_store, tmp_path / "outbox")}


def book_args(**overrides: object) -> BookInput:
    """The planted bookable request from the demo (PT-1077 with PRV-02 on Tuesday 10:30)."""
    values: dict[str, object] = {
        "provider_id": "PRV-02",
        "patient_id": "PT-1077",
        "visit_type": "follow_up",
        "start": "2026-12-15T10:30",
        "note": "test booking",
    }
    values.update(overrides)
    return BookInput.model_validate(values)


def test_sample_data_loads_with_correct_types(sample_store: ScheduleStore) -> None:
    assert sample_store.clinic.now == datetime(2026, 12, 14, 8, 0)
    assert len(sample_store.providers) == 6
    assert len(sample_store.appointments) == 35
    assert sample_store.visit_types[VisitType.PROCEDURE].allowed_specialties == (
        Specialty.DERMATOLOGY,
        Specialty.CARDIOLOGY,
    )
    dermatology = sample_store.providers_with(Specialty.DERMATOLOGY)
    assert [p.provider_id for p in dermatology] == ["PRV-02", "PRV-03"]
    assert sample_store.next_appointment_id() == "APT-5036"


def test_invalid_csv_row_names_file_and_row(tmp_path: Path) -> None:
    path = tmp_path / "appointments.csv"
    path.write_text(
        "appointment_id,provider_id,patient_id,start,end,visit_type,status\n"
        "APT-0001,PRV-01,PT-0001,2026-12-14T10:00,2026-12-14T09:00,follow_up,booked\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"appointments\.csv row 2"):
        read_csv(path, Appointment)


def test_slot_minutes_must_divide_an_hour() -> None:
    with pytest.raises(ValidationError, match="divide 60"):
        ClinicConfig(
            clinic_name="x", now=datetime(2026, 1, 1), slot_minutes=7, booking_horizon_days=7
        )


def test_every_tool_exposes_an_openai_function_schema(tools: dict[str, Tool]) -> None:
    for tool in tools.values():
        schema = tool.schema()
        assert schema["type"] == "function"
        assert schema["function"]["parameters"]["type"] == "object"
    assert [name for name, tool in tools.items() if tool.requires_approval] == ["book_appointment"]


@pytest.mark.parametrize(
    "arguments",
    [
        {"visit_type": "follow_up"},  # neither specialty nor provider
        {"visit_type": "follow_up", "specialty": "dermatology", "provider_id": "PRV-02"},
    ],
)
def test_find_slots_needs_exactly_one_target(arguments: dict[str, str]) -> None:
    with pytest.raises(ValidationError, match="exactly one"):
        FindSlotsInput.model_validate(arguments)


@pytest.mark.parametrize(("field", "value"), [("days", 15), ("limit", 21)])
def test_find_slots_bounds(field: str, value: int) -> None:
    with pytest.raises(ValidationError):
        FindSlotsInput.model_validate(
            {"specialty": "dermatology", "visit_type": "follow_up", field: value}
        )


def test_booking_input_rejects_utc_offsets() -> None:
    with pytest.raises(ValidationError, match="clinic local time"):
        BookingInput.model_validate(
            {
                "provider_id": "PRV-01",
                "patient_id": "PT-1042",
                "visit_type": "follow_up",
                "start": "2026-12-15T09:00+00:00",
            }
        )


def test_list_providers_filters_by_specialty(tools: dict[str, Tool]) -> None:
    result = tools["list_providers"].handler(ListProvidersInput(specialty=Specialty.PEDIATRICS))
    assert result == [
        {
            "provider_id": "PRV-04",
            "display_name": "Dr. Grace Whitaker",
            "specialty": "pediatrics",
            "visit_types": ["new_patient", "follow_up", "telehealth"],
        }
    ]


def test_find_slots_defaults_to_the_clinic_date(tools: dict[str, Tool]) -> None:
    args = FindSlotsInput(provider_id="PRV-05", visit_type=VisitType.PROCEDURE, limit=2)
    result = tools["find_available_slots"].handler(args)
    assert (result["from_date"], result["to_date"]) == ("2026-12-14", "2026-12-20")
    assert result["duration_minutes"] == 60
    assert [(s["start"], s["time"]) for s in result["slots"]] == [
        ("2026-12-14T09:00", "09:00-10:00"),  # APT-5027 fills 08:00-09:00
        ("2026-12-14T09:15", "09:15-10:15"),
    ]


def test_provider_schedule_shows_time_off_and_free_time(tools: dict[str, Tool]) -> None:
    args = ScheduleInput(provider_id="PRV-05", date=date(2026, 12, 15))
    result = tools["get_provider_schedule"].handler(args)
    assert [a["appointment_id"] for a in result["appointments"]] == ["APT-5015", "APT-5028"]
    assert result["time_off"] == [
        {"from": "2026-12-15 13:00", "to": "2026-12-15 17:00", "reason": "admin"}
    ]
    assert result["free"] == ["08:00-08:45", "09:15-09:30", "10:00-12:00"]


def test_unknown_provider_raises_lookup_error(tools: dict[str, Tool]) -> None:
    with pytest.raises(LookupError, match="PRV-99"):
        tools["get_provider_schedule"].handler(
            ScheduleInput(provider_id="PRV-99", date=date(2026, 12, 15))
        )


def test_check_booking_tool_reports_violations(tools: dict[str, Tool]) -> None:
    args = BookingInput(
        provider_id="PRV-01",
        patient_id="PT-1042",
        visit_type=VisitType.FOLLOW_UP,
        start=datetime(2026, 12, 15, 9, 0),
    )
    result = tools["check_booking"].handler(args)
    assert result["bookable"] is False
    assert result["time"] == "2026-12-15 09:00-09:30"
    assert [v["code"] for v in result["violations"]] == ["patient_conflict"]


def test_booking_writes_audit_file_and_blocks_the_slot(
    tools: dict[str, Tool], sample_store: ScheduleStore, tmp_path: Path
) -> None:
    result = tools["book_appointment"].handler(book_args())
    assert result["appointment_id"] == "APT-5036"
    saved = json.loads((tmp_path / "outbox" / "booking-APT-5036.json").read_text("utf-8"))
    assert (saved["provider_id"], saved["start"], saved["end"]) == (
        "PRV-02",
        "2026-12-15T10:30",
        "2026-12-15T11:00",
    )
    assert sample_store.appointments["APT-5036"].is_active
    with pytest.raises(ValueError, match="already booked"):
        tools["book_appointment"].handler(book_args())  # the same slot cannot be booked twice
    assert len(sample_store.appointments) == 36


def test_booking_is_rechecked_and_refused_without_side_effects(
    tools: dict[str, Tool], sample_store: ScheduleStore, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="Cannot book"):
        tools["book_appointment"].handler(book_args(start="2026-12-15T12:15"))
    assert not (tmp_path / "outbox").exists()
    assert len(sample_store.appointments) == 35
