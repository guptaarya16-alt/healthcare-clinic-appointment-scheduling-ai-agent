"""
Loads the synthetic data files into validated, in-memory objects.

``ScheduleStore`` is a tiny in-memory repository. The scheduling logic and the tools ask it for
providers, working hours and appointments instead of reading files, so storage could become a
database later without changing ``scheduling.py``, the tools or the agent.

Reference data (clinic settings, providers, visit types, working hours, time off) is read-only.
Appointments are the one mutable part: ``add_appointment`` is called by the approved booking tool,
so a booked slot immediately blocks the same time for the next request.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from .models import (
    Appointment,
    ClinicConfig,
    Provider,
    Specialty,
    TimeOff,
    VisitType,
    VisitTypeRule,
    WorkingHours,
)

ModelT = TypeVar("ModelT", bound=BaseModel)


def read_csv(path: Path, model: type[ModelT]) -> list[ModelT]:
    """Read a CSV file into validated models.

    Blank cells become ``None`` so optional fields work naturally.

    Raises:
        ValueError: a row fails validation; the message names the file and row number.
    """
    records: list[ModelT] = []
    with path.open(newline="", encoding="utf-8") as handle:
        # Row 1 is the header, so the first data row is row 2 - matching what a spreadsheet shows.
        for row_number, row in enumerate(csv.DictReader(handle), start=2):
            cleaned = {key: (value.strip() or None) for key, value in row.items()}
            try:
                records.append(model.model_validate(cleaned))
            except ValidationError as exc:
                raise ValueError(f"{path.name} row {row_number}: {exc}") from exc
    return records


@dataclass
class ScheduleStore:
    """Clinic settings, reference data and appointments, indexed by id."""

    clinic: ClinicConfig
    providers: dict[str, Provider]
    visit_types: dict[VisitType, VisitTypeRule]
    working_hours: list[WorkingHours]
    time_off: list[TimeOff]
    appointments: dict[str, Appointment]  # keeps file order, then booking order

    def provider(self, provider_id: str) -> Provider:
        """Return one provider.

        Raises:
            LookupError: unknown provider id (reported back to the agent, not a crash).
        """
        provider = self.providers.get(provider_id.upper())
        if provider is None:
            known = ", ".join(self.providers)
            raise LookupError(f"Provider {provider_id} was not found. Known providers: {known}.")
        return provider

    def visit_rule(self, visit_type: VisitType) -> VisitTypeRule:
        """Return the duration and allowed specialties of a visit type.

        Raises:
            LookupError: the visit type is missing from ``visit_types.csv``.
        """
        rule = self.visit_types.get(visit_type)
        if rule is None:
            raise LookupError(f"Visit type {visit_type} is not configured.")
        return rule

    def providers_with(self, specialty: Specialty | None = None) -> list[Provider]:
        """Providers of one specialty (or all), sorted by id for deterministic output."""
        return sorted(
            (p for p in self.providers.values() if specialty is None or p.specialty == specialty),
            key=lambda p: p.provider_id,
        )

    @cached_property
    def hours_by_provider_day(self) -> dict[tuple[str, int], list[WorkingHours]]:
        """Working blocks grouped by ``(provider_id, weekday)``.

        Built once in O(n) so each lookup is O(1). Working hours never change at runtime, so the
        cache never goes stale (appointments, which do change, are deliberately not cached).
        """
        index: defaultdict[tuple[str, int], list[WorkingHours]] = defaultdict(list)
        for block in self.working_hours:
            index[(block.provider_id, block.weekday)].append(block)
        return dict(index)

    def active_appointments(self) -> Iterator[Appointment]:
        """Booked appointments only; cancelled rows never block time."""
        return (a for a in self.appointments.values() if a.is_active)

    def next_appointment_id(self) -> str:
        """The next free id: one more than the highest existing number (APT-5035 -> APT-5036)."""
        highest = max((int(a.appointment_id[4:]) for a in self.appointments.values()), default=0)
        return f"APT-{highest + 1:04d}"

    def add_appointment(self, appointment: Appointment) -> None:
        """Store a new appointment.

        Raises:
            ValueError: the appointment id already exists.
        """
        if appointment.appointment_id in self.appointments:
            raise ValueError(f"Appointment {appointment.appointment_id} already exists.")
        self.appointments[appointment.appointment_id] = appointment


def load_store(data_dir: Path) -> ScheduleStore:
    """Load ``clinic.json`` and every CSV file in ``data_dir`` into a ``ScheduleStore``.

    Raises:
        ValueError: a file contains an invalid row or an appointment names an unknown provider.
    """
    clinic = ClinicConfig.model_validate_json((data_dir / "clinic.json").read_text("utf-8"))
    providers = {p.provider_id: p for p in read_csv(data_dir / "providers.csv", Provider)}
    appointments = {
        a.appointment_id: a for a in read_csv(data_dir / "appointments.csv", Appointment)
    }
    unknown = sorted({a.provider_id for a in appointments.values()} - providers.keys())
    if unknown:
        raise ValueError(f"appointments.csv references unknown providers: {', '.join(unknown)}")
    return ScheduleStore(
        clinic=clinic,
        providers=providers,
        visit_types={
            v.visit_type: v for v in read_csv(data_dir / "visit_types.csv", VisitTypeRule)
        },
        working_hours=read_csv(data_dir / "working_hours.csv", WorkingHours),
        time_off=read_csv(data_dir / "time_off.csv", TimeOff),
        appointments=appointments,
    )
