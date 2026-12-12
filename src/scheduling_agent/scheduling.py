"""
Interval scheduling - the core algorithms behind every availability answer.

Why this module exists
----------------------
"When is Dr. X free?" is an interval problem. A provider's free time on a day is

    free = working blocks - (booked appointments + time off)

and bookable slots are the grid-aligned start times inside the free intervals where the whole
visit fits. "Who is free first?" is then a k-way merge of each provider's time-sorted slots.

Everything here is deterministic, standard-library Python and independent of the agent: the tools
call these functions, and the LLM only explains the results. All datetimes are naive clinic-local
times; the clinic's fixed ``now`` (from ``clinic.json``) replaces the real clock.

Intervals are half-open, ``[start, end)``: an appointment 09:00-09:30 and another 09:30-10:00
touch but do not overlap, which is exactly how back-to-back bookings behave.
"""

from __future__ import annotations

import heapq
import itertools
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import NamedTuple

from .data import ScheduleStore
from .models import (
    PATIENT_ID_PATTERN,
    ClinicConfig,
    Violation,
    ViolationCode,
    VisitType,
)

WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
PATIENT_ID = re.compile(PATIENT_ID_PATTERN)


def fmt_dt(moment: datetime) -> str:
    """Format as ``2026-12-15 09:00`` (locale-independent)."""
    return moment.strftime("%Y-%m-%d %H:%M")


def fmt_time(moment: datetime) -> str:
    """Format as ``09:00``."""
    return moment.strftime("%H:%M")


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open time range ``[start, end)``.

    ``order=True`` sorts intervals by ``(start, end)``, which is what the merge needs.

    Raises:
        ValueError: ``start`` is not strictly before ``end`` (empty or reversed range).
    """

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        if self.start >= self.end:
            raise ValueError(f"Interval start {self.start} must be before end {self.end}")

    def overlaps(self, other: Interval) -> bool:
        """True when the ranges share time. Touching ranges (end == start) do not overlap."""
        return self.start < other.end and other.start < self.end

    def contains(self, other: Interval) -> bool:
        """True when ``other`` lies completely inside this range."""
        return self.start <= other.start and other.end <= self.end

    def label(self) -> str:
        """``09:00-09:30`` for a same-day range, full dates otherwise."""
        if self.start.date() == self.end.date():
            return f"{fmt_time(self.start)}-{fmt_time(self.end)}"
        return f"{fmt_dt(self.start)} to {fmt_dt(self.end)}"


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Sort intervals and merge the ones that overlap or touch.

    Example: 09:00-10:00, 09:30-11:00, 11:00-11:30 -> 09:00-11:30. Touching intervals are merged
    too, because two back-to-back appointments form one continuous busy period.

    Complexity: O(n log n) for the sort, then one O(n) pass.
    """
    merged: list[Interval] = []
    for current in sorted(intervals):
        if merged and current.start <= merged[-1].end:
            if current.end > merged[-1].end:  # a nested interval adds nothing
                merged[-1] = Interval(merged[-1].start, current.end)
        else:
            merged.append(current)
    return merged


def subtract_intervals(base: Iterable[Interval], busy: Iterable[Interval]) -> list[Interval]:
    """Return the parts of ``base`` not covered by any ``busy`` interval.

    Both lists are merged (sorted, disjoint) first. Then a two-pointer sweep walks them together:
    ``cursor`` marks how far into the current base block we have accounted for; each busy
    interval that overlaps the block cuts out its part, and the gap before it is free time.

    A busy interval may cover several base blocks (for example a multi-day conference), so the
    inner pointer ``k`` restarts at ``j`` for each block; ``j`` only skips busy intervals that end
    before the block starts. Because both lists are disjoint and sorted, the number of
    (block, busy) pairs visited is at most n + m.

    Complexity: O(n log n + m log m) to sort, then O(n + m) for the sweep.
    """
    blocks = merge_intervals(base)
    cuts = merge_intervals(busy)
    free: list[Interval] = []
    j = 0
    for block in blocks:
        while j < len(cuts) and cuts[j].end <= block.start:
            j += 1  # this busy interval ends before the block: never relevant again
        cursor = block.start
        k = j
        while k < len(cuts) and cuts[k].start < block.end:
            if cuts[k].start > cursor:
                free.append(Interval(cursor, cuts[k].start))
            cursor = max(cursor, cuts[k].end)
            k += 1
        if cursor < block.end:
            free.append(Interval(cursor, block.end))
    return free


def align_up(moment: datetime, slot_minutes: int) -> datetime:
    """Round ``moment`` up to the next slot boundary (09:07 -> 09:15 for 15-minute slots)."""
    midnight = datetime.combine(moment.date(), time.min)
    slot = timedelta(minutes=slot_minutes)
    steps = -((midnight - moment) // slot)  # ceiling division of (moment - midnight) / slot
    return midnight + steps * slot


def is_aligned(moment: datetime, slot_minutes: int) -> bool:
    """True when ``moment`` is exactly on the slot grid (09:15 yes, 09:10 no)."""
    midnight = datetime.combine(moment.date(), time.min)
    return (moment - midnight) % timedelta(minutes=slot_minutes) == timedelta(0)


def day_window(day: date) -> Interval:
    """The whole calendar day ``[00:00, next day 00:00)``."""
    start = datetime.combine(day, time.min)
    return Interval(start, start + timedelta(days=1))


def working_blocks(store: ScheduleStore, provider_id: str, day: date) -> list[Interval]:
    """The provider's working blocks on ``day``, e.g. 08:00-12:00 and 13:00-17:00.

    An empty list means the provider does not work that day (weekends, part-time days).
    """
    hours = store.hours_by_provider_day.get((provider_id, day.weekday()), [])
    return merge_intervals(
        Interval(datetime.combine(day, h.start), datetime.combine(day, h.end)) for h in hours
    )


def busy_intervals(store: ScheduleStore, provider_id: str, day: date) -> list[Interval]:
    """Booked appointments and time off of one provider that touch ``day``, merged.

    Cancelled appointments are skipped, so their time becomes free again. Time off is not clipped
    to the day: ``subtract_intervals`` handles intervals that extend past a working block.
    Complexity: O(A + T) for A appointments and T time-off rows (fine for a small clinic; a
    database would use an index on (provider_id, start)).
    """
    window = day_window(day)
    candidates = [
        Interval(a.start, a.end)
        for a in store.active_appointments()
        if a.provider_id == provider_id
    ]
    candidates += [Interval(t.start, t.end) for t in store.time_off if t.provider_id == provider_id]
    return merge_intervals(i for i in candidates if i.overlaps(window))


def free_intervals(store: ScheduleStore, provider_id: str, day: date) -> list[Interval]:
    """Free time = working blocks minus busy time."""
    return subtract_intervals(
        working_blocks(store, provider_id, day), busy_intervals(store, provider_id, day)
    )


def free_slots(
    store: ScheduleStore, provider_id: str, day: date, duration: timedelta
) -> Iterator[datetime]:
    """Yield bookable start times on ``day`` in time order.

    A start time is yielded when it is on the slot grid, is not before the clinic's ``now`` and
    not after the booking horizon, and ``start + duration`` still fits inside one free interval.
    It is a generator, so callers that need only the first few slots never compute the rest.
    """
    clinic = store.clinic
    step = timedelta(minutes=clinic.slot_minutes)
    for free in free_intervals(store, provider_id, day):
        start = align_up(max(free.start, clinic.now), clinic.slot_minutes)
        while start + duration <= free.end and start < clinic.horizon_end:
            yield start
            start += step


class Slot(NamedTuple):
    """A candidate appointment. Tuples compare field by field, so slots sort by time and then by
    provider id - the deterministic tie-break used by ``earliest_slots``."""

    start: datetime
    provider_id: str


def _slot_stream(
    store: ScheduleStore, provider_id: str, duration: timedelta, start_day: date, days: int
) -> Iterator[Slot]:
    """One provider's slots over ``days`` days, lazily and in time order."""
    for offset in range(days):
        day = start_day + timedelta(days=offset)
        for start in free_slots(store, provider_id, day, duration):
            yield Slot(start, provider_id)


def earliest_slots(
    store: ScheduleStore,
    provider_ids: Iterable[str],
    visit_type: VisitType,
    start_day: date,
    days: int,
    limit: int,
) -> list[Slot]:
    """The first ``limit`` free slots across several providers, earliest first.

    Each provider contributes a lazy, time-sorted stream of slots. ``heapq.merge`` performs a
    k-way merge: it keeps one "head" slot per provider in a heap of size p and repeatedly pops the
    smallest. ``itertools.islice`` stops after ``limit`` slots, so later days are never computed.
    Cost after setup: O(limit * log p) heap work, plus computing the free intervals of only the
    days that are actually reached. Providers that do not offer ``visit_type`` are skipped.

    Raises:
        LookupError: unknown provider or visit type.
        ValueError: ``days`` or ``limit`` < 1, or no selected provider offers the visit type.
    """
    if days < 1 or limit < 1:
        raise ValueError("days and limit must be at least 1")
    rule = store.visit_rule(visit_type)
    providers = [store.provider(provider_id) for provider_id in provider_ids]
    offering = [p.provider_id for p in providers if rule.allows(p.specialty)]
    if not offering:
        specialties = sorted({p.specialty.value for p in providers})
        raise ValueError(
            f"{visit_type} visits are not offered by {', '.join(specialties) or 'these providers'}"
            f"; only by: {', '.join(rule.allowed_specialties)}."
        )
    streams = [_slot_stream(store, pid, rule.duration, start_day, days) for pid in offering]
    return list(itertools.islice(heapq.merge(*streams), limit))


def check_booking(
    store: ScheduleStore,
    provider_id: str,
    patient_id: str,
    visit_type: VisitType,
    start: datetime,
) -> list[Violation]:
    """Check every booking constraint and return ALL violations (an empty list = bookable).

    Returning every reason at once lets the front desk fix a request in one go instead of
    discovering problems one by one. Checks that need a valid provider or patient id are skipped
    when that id is invalid (they would only add noise).

    Raises:
        LookupError: the visit type is not configured.
    """
    rule = store.visit_rule(visit_type)
    visit = Interval(start, start + rule.duration)
    provider = store.providers.get(provider_id.upper())
    violations: list[Violation] = []
    if provider is None:
        message = f"Provider {provider_id} does not exist."
        violations.append(Violation(code=ViolationCode.UNKNOWN_PROVIDER, message=message))
    valid_patient = PATIENT_ID.match(patient_id) is not None
    if not valid_patient:
        message = f"Patient id '{patient_id}' is not in the format PT-#### (for example PT-1042)."
        violations.append(Violation(code=ViolationCode.INVALID_PATIENT_ID, message=message))
    if provider is not None and not rule.allows(provider.specialty):
        message = (
            f"{provider.provider_id} ({provider.specialty}) does not offer {visit_type} visits; "
            f"they are offered by: {', '.join(rule.allowed_specialties)}."
        )
        violations.append(Violation(code=ViolationCode.VISIT_TYPE_NOT_OFFERED, message=message))
    violations += _timing_violations(store.clinic, visit)
    if provider is not None:
        violations += _provider_violations(store, provider.provider_id, visit)
    if valid_patient:
        violations += _patient_violations(store, patient_id, visit)
    return violations


def _timing_violations(clinic: ClinicConfig, visit: Interval) -> list[Violation]:
    """Slot grid, past and booking-horizon checks (they do not depend on the provider)."""
    violations: list[Violation] = []
    if not is_aligned(visit.start, clinic.slot_minutes):
        starts = ", ".join(f":{minute:02d}" for minute in range(0, 60, clinic.slot_minutes))
        message = (
            f"Start {fmt_time(visit.start)} is not on the {clinic.slot_minutes}-minute grid "
            f"(appointments start at {starts})."
        )
        violations.append(Violation(code=ViolationCode.OFF_SLOT_GRID, message=message))
    if visit.start < clinic.now:
        message = f"{fmt_dt(visit.start)} is before the current clinic time {fmt_dt(clinic.now)}."
        violations.append(Violation(code=ViolationCode.IN_PAST, message=message))
    elif visit.start >= clinic.horizon_end:
        message = (
            f"{fmt_dt(visit.start)} is beyond the {clinic.booking_horizon_days}-day booking "
            f"horizon (bookings must start before {fmt_dt(clinic.horizon_end)})."
        )
        violations.append(Violation(code=ViolationCode.BEYOND_HORIZON, message=message))
    return violations


def _provider_violations(
    store: ScheduleStore, provider_id: str, visit: Interval
) -> list[Violation]:
    """Working hours, existing provider appointments and provider time off."""
    violations: list[Violation] = []
    day = visit.start.date()
    blocks = working_blocks(store, provider_id, day)
    if not any(block.contains(visit) for block in blocks):
        when = f"{WEEKDAYS[day.weekday()]} {day.isoformat()}"
        if blocks:
            hours = ", ".join(block.label() for block in blocks)
            message = (
                f"{visit.label()} is outside {provider_id}'s working hours on {when} ({hours})."
            )
        else:
            message = f"{provider_id} does not work on {when}."
        violations.append(Violation(code=ViolationCode.OUTSIDE_WORKING_HOURS, message=message))
    clashes = [
        a
        for a in store.active_appointments()
        if a.provider_id == provider_id and visit.overlaps(Interval(a.start, a.end))
    ]
    if clashes:
        booked = ", ".join(
            f"{a.appointment_id} {Interval(a.start, a.end).label()}" for a in clashes
        )
        message = f"{provider_id} is already booked at that time ({booked})."
        violations.append(Violation(code=ViolationCode.PROVIDER_BOOKED, message=message))
    for off in store.time_off:
        if off.provider_id == provider_id and visit.overlaps(Interval(off.start, off.end)):
            message = (
                f"{provider_id} is away ({off.reason}) from {fmt_dt(off.start)} "
                f"to {fmt_dt(off.end)}."
            )
            violations.append(Violation(code=ViolationCode.PROVIDER_TIME_OFF, message=message))
    return violations


def _patient_violations(store: ScheduleStore, patient_id: str, visit: Interval) -> list[Violation]:
    """A patient cannot be in two appointments at once, with any provider."""
    clashes = [
        a
        for a in store.active_appointments()
        if a.patient_id == patient_id and visit.overlaps(Interval(a.start, a.end))
    ]
    if not clashes:
        return []
    details = "; ".join(
        f"{a.appointment_id} with {a.provider_id} on {fmt_dt(a.start)}-{fmt_time(a.end)}"
        for a in clashes
    )
    message = f"{patient_id} already has an overlapping appointment: {details}."
    return [Violation(code=ViolationCode.PATIENT_CONFLICT, message=message)]
