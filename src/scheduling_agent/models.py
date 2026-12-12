"""
Domain models for clinic appointment scheduling.

Every row loaded from the data files is validated by one of these Pydantic models, so the rest of
the code can trust its types (times are ``datetime``/``time``, visit types are enums) instead of
re-checking strings everywhere. All data is synthetic: patients are opaque ids such as
``PT-1042`` and providers have invented names.

Times are naive local datetimes in clinic time (no time zone). That keeps the sample simple; see
the limitations section of the architecture document.
"""

from __future__ import annotations

from datetime import datetime, time, timedelta
from enum import StrEnum
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PROVIDER_ID_PATTERN = r"^PRV-\d{2}$"
PATIENT_ID_PATTERN = r"^PT-\d{4}$"
APPOINTMENT_ID_PATTERN = r"^APT-\d{4}$"


class Record(BaseModel):
    """Base for loaded records: immutable, and unknown columns are rejected."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class Specialty(StrEnum):
    """Clinical specialties offered by the clinic."""

    FAMILY_MEDICINE = "family_medicine"
    DERMATOLOGY = "dermatology"
    PEDIATRICS = "pediatrics"
    CARDIOLOGY = "cardiology"


class VisitType(StrEnum):
    """Kinds of appointment; each has a fixed duration (see ``visit_types.csv``)."""

    NEW_PATIENT = "new_patient"
    FOLLOW_UP = "follow_up"
    PROCEDURE = "procedure"
    TELEHEALTH = "telehealth"


class ClinicConfig(Record):
    """Clinic-wide settings from ``clinic.json``.

    ``now`` is a fixed reference time used instead of the real clock, so every run and every test
    sees the same "present" and gets the same answers.
    """

    clinic_name: str
    now: datetime
    slot_minutes: int = Field(gt=0, le=60)
    booking_horizon_days: int = Field(gt=0, le=90)

    @field_validator("slot_minutes")
    @classmethod
    def _divides_an_hour(cls, value: int) -> int:
        """A slot grid such as 15 or 20 minutes must line up with every full hour."""
        if 60 % value:
            raise ValueError("slot_minutes must divide 60 (for example 10, 15, 20 or 30)")
        return value

    @property
    def horizon_end(self) -> datetime:
        """Appointments must start before this moment."""
        return self.now + timedelta(days=self.booking_horizon_days)


class Provider(Record):
    """A clinician who sees patients."""

    provider_id: str = Field(pattern=PROVIDER_ID_PATTERN)
    display_name: str
    specialty: Specialty


class VisitTypeRule(Record):
    """Duration of a visit type and the specialties that offer it."""

    visit_type: VisitType
    duration_minutes: int = Field(gt=0, le=240)
    allowed_specialties: tuple[Specialty, ...] = ()  # empty = every specialty offers it

    @field_validator("allowed_specialties", mode="before")
    @classmethod
    def _split_specialties(cls, value: object) -> object:
        """The CSV stores the list as ``"dermatology;cardiology"``; convert it to a tuple."""
        if value is None:
            return ()
        if isinstance(value, str):
            return tuple(part.strip() for part in value.split(";") if part.strip())
        return value

    @property
    def duration(self) -> timedelta:
        """Length of one visit of this type."""
        return timedelta(minutes=self.duration_minutes)

    def allows(self, specialty: Specialty) -> bool:
        """True when providers of ``specialty`` offer this visit type."""
        return not self.allowed_specialties or specialty in self.allowed_specialties


class WorkingHours(Record):
    """One working block of a provider on one weekday, e.g. Monday 08:00-12:00.

    A lunch break is simply the gap between two blocks on the same day.
    """

    provider_id: str = Field(pattern=PROVIDER_ID_PATTERN)
    weekday: int = Field(ge=0, le=6)  # 0 = Monday ... 6 = Sunday, like date.weekday()
    start: time
    end: time

    @model_validator(mode="after")
    def _start_before_end(self) -> Self:
        if self.start >= self.end:
            raise ValueError("start must be before end")
        return self


class TimeOff(Record):
    """A period when a provider is unavailable (may span several days)."""

    provider_id: str = Field(pattern=PROVIDER_ID_PATTERN)
    start: datetime
    end: datetime
    reason: Literal["conference", "admin", "vacation"]

    @model_validator(mode="after")
    def _start_before_end(self) -> Self:
        if self.start >= self.end:
            raise ValueError("start must be before end")
        return self


class Appointment(Record):
    """A booked or cancelled appointment. Only ``booked`` rows block time."""

    appointment_id: str = Field(pattern=APPOINTMENT_ID_PATTERN)
    provider_id: str = Field(pattern=PROVIDER_ID_PATTERN)
    patient_id: str = Field(pattern=PATIENT_ID_PATTERN)
    start: datetime
    end: datetime
    visit_type: VisitType
    status: Literal["booked", "cancelled"]

    @model_validator(mode="after")
    def _start_before_end(self) -> Self:
        if self.start >= self.end:
            raise ValueError("start must be before end")
        return self

    @property
    def is_active(self) -> bool:
        """Cancelled appointments free their time, so they are ignored as busy time."""
        return self.status == "booked"


class ViolationCode(StrEnum):
    """Every reason a requested booking can be impossible."""

    UNKNOWN_PROVIDER = "unknown_provider"
    INVALID_PATIENT_ID = "invalid_patient_id"
    VISIT_TYPE_NOT_OFFERED = "visit_type_not_offered"
    OFF_SLOT_GRID = "off_slot_grid"
    IN_PAST = "in_past"
    BEYOND_HORIZON = "beyond_horizon"
    OUTSIDE_WORKING_HOURS = "outside_working_hours"
    PROVIDER_BOOKED = "provider_booked"
    PROVIDER_TIME_OFF = "provider_time_off"
    PATIENT_CONFLICT = "patient_conflict"


class Violation(BaseModel):
    """One violated booking constraint, with a message a front-desk user can read."""

    code: ViolationCode
    message: str
