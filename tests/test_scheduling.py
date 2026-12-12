"""Unit tests for the interval algorithms, slot search and booking checks in scheduling.py."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pytest

from scheduling_agent.data import ScheduleStore
from scheduling_agent.models import Specialty, VisitType
from scheduling_agent.scheduling import (
    Interval,
    Slot,
    align_up,
    check_booking,
    earliest_slots,
    free_slots,
    is_aligned,
    merge_intervals,
    subtract_intervals,
    working_blocks,
)

MONDAY = date(2026, 12, 14)  # the clinic's "now" is Monday 2026-12-14 08:00
TUESDAY = date(2026, 12, 15)
WEDNESDAY = date(2026, 12, 16)
SATURDAY = date(2026, 12, 19)
THIRTY_MINUTES = timedelta(minutes=30)


def iv(start: str, end: str, day: date = MONDAY) -> Interval:
    """Build an interval on ``day`` from "HH:MM" strings."""
    return Interval(
        datetime.fromisoformat(f"{day}T{start}"), datetime.fromisoformat(f"{day}T{end}")
    )


def at(text: str) -> datetime:
    return datetime.fromisoformat(text)


# --- Interval, merge and subtract -----------------------------------------------------------


@pytest.mark.parametrize(("start", "end"), [("09:00", "09:00"), ("10:00", "09:00")])
def test_interval_rejects_empty_or_reversed_ranges(start: str, end: str) -> None:
    with pytest.raises(ValueError, match="must be before"):
        iv(start, end)


def test_half_open_intervals_touch_but_do_not_overlap() -> None:
    assert not iv("09:00", "09:30").overlaps(iv("09:30", "10:00"))
    assert iv("09:00", "09:31").overlaps(iv("09:30", "10:00"))
    assert iv("08:00", "12:00").contains(iv("11:30", "12:00"))
    assert not iv("08:00", "12:00").contains(iv("11:45", "12:15"))


def test_merge_empty_input() -> None:
    assert merge_intervals([]) == []


def test_merge_sorts_and_joins_overlapping_adjacent_and_nested() -> None:
    intervals = [
        iv("13:00", "14:00"),
        iv("09:00", "10:00"),
        iv("09:30", "11:00"),  # overlaps the previous one
        iv("11:00", "11:30"),  # adjacent: touching busy periods form one block
        iv("09:15", "09:45"),  # nested: adds nothing
    ]
    assert merge_intervals(intervals) == [iv("09:00", "11:30"), iv("13:00", "14:00")]


def test_subtract_with_no_busy_time_returns_the_base() -> None:
    base = [iv("08:00", "12:00"), iv("13:00", "17:00")]
    assert subtract_intervals(base, []) == base


def test_subtract_from_empty_base() -> None:
    assert subtract_intervals([], [iv("09:00", "10:00")]) == []


def test_subtract_cuts_holes_and_keeps_touching_boundaries_free() -> None:
    base = [iv("08:00", "12:00")]
    busy = [iv("07:00", "08:00"), iv("09:00", "09:30"), iv("12:00", "13:00")]
    # 07:00-08:00 and 12:00-13:00 only touch the block, so nothing is removed at the edges.
    assert subtract_intervals(base, busy) == [iv("08:00", "09:00"), iv("09:30", "12:00")]


def test_subtract_busy_interval_spanning_several_blocks() -> None:
    base = [iv("08:00", "12:00"), iv("13:00", "17:00")]
    busy = [iv("11:00", "14:00"), iv("16:00", "16:30")]
    assert subtract_intervals(base, busy) == [
        iv("08:00", "11:00"),
        iv("14:00", "16:00"),
        iv("16:30", "17:00"),
    ]


def test_subtract_everything_busy_leaves_nothing() -> None:
    assert subtract_intervals([iv("08:00", "12:00")], [iv("07:00", "18:00")]) == []


# --- Slot grid ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("moment", "expected"),
    [("09:00", "09:00"), ("09:01", "09:15"), ("23:50", "2026-12-15T00:00")],
)
def test_align_up_to_the_15_minute_grid(moment: str, expected: str) -> None:
    result = align_up(at(f"2026-12-14T{moment}"), 15)
    assert result == at(expected if "T" in expected else f"2026-12-14T{expected}")


def test_is_aligned() -> None:
    assert is_aligned(at("2026-12-14T09:45"), 15)
    assert not is_aligned(at("2026-12-14T09:10"), 15)


# --- Working blocks and free slots ------------------------------------------------------------


def test_working_blocks_have_a_lunch_gap(sample_store: ScheduleStore) -> None:
    assert working_blocks(sample_store, "PRV-01", MONDAY) == [
        iv("08:00", "12:00"),
        iv("13:00", "17:00"),
    ]
    assert working_blocks(sample_store, "PRV-01", SATURDAY) == []
    assert working_blocks(sample_store, "PRV-06", TUESDAY) == []  # part-time: Mon/Wed/Fri


def test_free_slots_are_aligned_and_never_straddle_lunch(sample_store: ScheduleStore) -> None:
    slots = list(free_slots(sample_store, "PRV-01", WEDNESDAY, THIRTY_MINUTES))
    assert all(is_aligned(start, 15) for start in slots)
    assert at("2026-12-16T11:30") in slots  # 11:30-12:00 ends exactly at lunch
    assert at("2026-12-16T11:45") not in slots  # 11:45-12:15 would run into lunch
    assert at("2026-12-16T13:00") not in slots  # APT-5020 13:00-13:20 is booked
    assert slots[slots.index(at("2026-12-16T11:30")) + 1] == at("2026-12-16T13:30")


def test_free_slots_never_start_before_clinic_now(sample_store: ScheduleStore) -> None:
    sample_store.clinic = sample_store.clinic.model_copy(update={"now": at("2026-12-16T09:07")})
    slots = list(free_slots(sample_store, "PRV-01", WEDNESDAY, THIRTY_MINUTES))
    assert slots[0] == at("2026-12-16T09:15")


def test_cancelled_appointment_frees_its_time(sample_store: ScheduleStore) -> None:
    # APT-5008 (PRV-02, Monday 14:00-14:30) is cancelled; it is the only gap that afternoon.
    slots = list(free_slots(sample_store, "PRV-02", MONDAY, THIRTY_MINUTES))
    assert slots == [at("2026-12-14T14:00")]
    start = at("2026-12-14T14:00")
    assert check_booking(sample_store, "PRV-02", "PT-2000", VisitType.FOLLOW_UP, start) == []


# --- earliest_slots: k-way merge ----------------------------------------------------------------


def test_dermatology_earliest_slot_is_found_by_the_merge(sample_store: ScheduleStore) -> None:
    """Planted scenario 1: PRV-02 is full on Monday morning and PRV-03 is at a conference."""
    slots = earliest_slots(sample_store, ["PRV-02", "PRV-03"], VisitType.FOLLOW_UP, MONDAY, 7, 5)
    assert slots == [
        Slot(at("2026-12-14T14:00"), "PRV-02"),
        Slot(at("2026-12-15T09:30"), "PRV-02"),
        Slot(at("2026-12-15T09:45"), "PRV-02"),
        Slot(at("2026-12-15T10:00"), "PRV-02"),
        Slot(at("2026-12-15T10:15"), "PRV-02"),
    ]
    later = earliest_slots(sample_store, ["PRV-03"], VisitType.FOLLOW_UP, MONDAY, 7, 1)
    assert later == [Slot(at("2026-12-17T09:30"), "PRV-03")]  # back after the conference


def test_merge_orders_by_time_then_provider_id(sample_store: ScheduleStore) -> None:
    ids = ["PRV-06", "PRV-01"]  # input order must not matter
    slots = earliest_slots(sample_store, ids, VisitType.FOLLOW_UP, MONDAY, 7, 6)
    assert slots == sorted(slots)
    assert slots[4:] == [
        Slot(at("2026-12-14T09:30"), "PRV-01"),  # tie at 09:30: PRV-01 before PRV-06
        Slot(at("2026-12-14T09:30"), "PRV-06"),
    ]


@pytest.mark.parametrize("limit", [1, 20])
def test_merge_respects_the_limit(sample_store: ScheduleStore, limit: int) -> None:
    slots = earliest_slots(sample_store, ["PRV-01"], VisitType.TELEHEALTH, MONDAY, 3, limit)
    assert len(slots) == limit


def test_procedure_is_not_offered_by_pediatrics(sample_store: ScheduleStore) -> None:
    """Planted scenario 3 (search side)."""
    with pytest.raises(ValueError, match="not offered by pediatrics"):
        earliest_slots(sample_store, ["PRV-04"], VisitType.PROCEDURE, MONDAY, 7, 5)


def test_earliest_slots_rejects_bad_arguments(sample_store: ScheduleStore) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        earliest_slots(sample_store, ["PRV-01"], VisitType.FOLLOW_UP, MONDAY, 0, 5)
    with pytest.raises(LookupError, match="PRV-99"):
        earliest_slots(sample_store, ["PRV-99"], VisitType.FOLLOW_UP, MONDAY, 1, 5)


@pytest.mark.parametrize("specialty", list(Specialty))
def test_every_found_slot_passes_the_booking_check(
    sample_store: ScheduleStore, specialty: Specialty
) -> None:
    ids = [p.provider_id for p in sample_store.providers_with(specialty)]
    for start, provider_id in earliest_slots(
        sample_store, ids, VisitType.NEW_PATIENT, MONDAY, 14, 20
    ):
        assert (
            check_booking(sample_store, provider_id, "PT-2000", VisitType.NEW_PATIENT, start) == []
        )


# --- check_booking: one test per violation ----------------------------------------------------


@pytest.mark.parametrize(
    ("provider_id", "patient_id", "visit_type", "start", "expected"),
    [
        ("PRV-99", "PT-2000", "follow_up", "2026-12-16T09:00", "unknown_provider"),
        ("PRV-01", "P-1", "follow_up", "2026-12-16T09:00", "invalid_patient_id"),
        ("PRV-04", "PT-2000", "procedure", "2026-12-16T13:00", "visit_type_not_offered"),
        ("PRV-01", "PT-2000", "follow_up", "2026-12-16T09:10", "off_slot_grid"),
        ("PRV-01", "PT-2000", "follow_up", "2026-12-11T09:00", "in_past"),
        ("PRV-01", "PT-2000", "follow_up", "2026-12-28T09:00", "beyond_horizon"),
        ("PRV-01", "PT-2000", "follow_up", "2026-12-16T12:15", "outside_working_hours"),
        ("PRV-01", "PT-2000", "follow_up", "2026-12-16T11:45", "outside_working_hours"),
        ("PRV-01", "PT-2000", "follow_up", "2026-12-19T09:00", "outside_working_hours"),
        ("PRV-02", "PT-2000", "follow_up", "2026-12-15T09:00", "provider_booked"),
        ("PRV-03", "PT-2000", "follow_up", "2026-12-15T09:00", "provider_time_off"),
        ("PRV-01", "PT-1042", "follow_up", "2026-12-15T09:00", "patient_conflict"),
    ],
)
def test_each_violation_is_detected(
    sample_store: ScheduleStore,
    provider_id: str,
    patient_id: str,
    visit_type: str,
    start: str,
    expected: str,
) -> None:
    violations = check_booking(
        sample_store, provider_id, patient_id, VisitType(visit_type), at(start)
    )
    assert [v.code for v in violations] == [expected]


def test_all_violations_are_returned_together(sample_store: ScheduleStore) -> None:
    violations = check_booking(
        sample_store, "PRV-04", "bad-id", VisitType.PROCEDURE, at("2026-12-19T12:10")
    )
    assert [v.code for v in violations] == [
        "invalid_patient_id",
        "visit_type_not_offered",
        "off_slot_grid",
        "outside_working_hours",
    ]


def test_planted_patient_double_booking_names_the_other_appointment(
    sample_store: ScheduleStore,
) -> None:
    """Planted scenario 2: PT-1042 already sees PRV-05 08:45-09:15 on 2026-12-15."""
    (violation,) = check_booking(
        sample_store, "PRV-01", "PT-1042", VisitType.FOLLOW_UP, at("2026-12-15T09:00")
    )
    assert "APT-5015 with PRV-05" in violation.message


def test_lunch_gap_and_saturday_messages(sample_store: ScheduleStore) -> None:
    """Planted scenario 4."""
    (lunch,) = check_booking(
        sample_store, "PRV-01", "PT-2000", VisitType.FOLLOW_UP, at("2026-12-16T12:15")
    )
    assert "08:00-12:00, 13:00-17:00" in lunch.message
    (weekend,) = check_booking(
        sample_store, "PRV-01", "PT-2000", VisitType.FOLLOW_UP, at("2026-12-19T09:00")
    )
    assert "does not work on Saturday 2026-12-19" in weekend.message


def test_booking_that_ends_when_the_next_one_starts_is_allowed(
    sample_store: ScheduleStore,
) -> None:
    # 10:30-11:00 touches APT-5014 (11:00-11:45): half-open intervals do not overlap.
    start = at("2026-12-15T10:30")
    assert check_booking(sample_store, "PRV-02", "PT-1077", VisitType.FOLLOW_UP, start) == []
