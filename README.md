# Clinic Appointment Scheduling AI Agent

[![CI](https://github.com/guptaarya16-alt/healthcare-clinic-appointment-scheduling-ai-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/guptaarya16-alt/healthcare-clinic-appointment-scheduling-ai-agent/actions/workflows/ci.yml)

A small, tool-calling AI agent that helps the front desk of a fictional outpatient clinic,
**Lakeside Family Clinic**, find and book appointments. It computes free time with interval
arithmetic (working hours minus appointments and time off), finds the earliest slots across several
providers with a k-way merge, explains **every** reason a requested time is impossible, and books an
appointment **only after a human approves**.

**Author:** Arya Gupta

> All data is synthetic and for learning and portfolio purposes only. This is not a tool for real
> clinical scheduling or patient decisions.

## What it does

Front-desk staff ask in plain English about six providers in four specialties (family medicine,
dermatology, pediatrics, cardiology):

- "Find the earliest follow-up appointment with dermatology."
- "Can patient PT-1042 see PRV-01 for a follow-up on 2026-12-15 at 09:00?"
- "Book patient PT-1077 with PRV-02 for a follow-up on 2026-12-15 at 10:30."
- "Show the schedule of PRV-05 on 2026-12-15."
- "Which doctors work in cardiology?"

A booking check reports all violated rules at once:

| Code | Meaning |
|---|---|
| `unknown_provider` | The provider id does not exist |
| `invalid_patient_id` | Patient id is not in the format `PT-####` |
| `visit_type_not_offered` | e.g. pediatrics does not offer `procedure` visits |
| `off_slot_grid` | Start is not on the 15-minute grid |
| `in_past` / `beyond_horizon` | Before the clinic's "now" or more than 14 days ahead |
| `outside_working_hours` | Lunch gap, weekend or part-time day |
| `provider_booked` / `provider_time_off` | Overlaps an appointment or a conference/vacation |
| `patient_conflict` | The patient already has an overlapping appointment |

## Demo

Output of `scheduling-agent demo` (offline mode, no API key needed; the booking is blocked because
nobody approved it):

```text
Question: Find the earliest follow-up appointment with dermatology.
  step 1: find_available_slots({"specialty": "dermatology", "provider_id": null, "visit_type": "follow_up", "from_date": null, "days": 7, "limit": 5}) -> ok

Earliest follow_up slots (30 min) for dermatology, 2026-12-14 to 2026-12-20:
  1. Monday 2026-12-14 14:00-14:30 - Dr. Priya Raman (PRV-02)
  2. Tuesday 2026-12-15 09:30-10:00 - Dr. Priya Raman (PRV-02)
  3. Tuesday 2026-12-15 09:45-10:15 - Dr. Priya Raman (PRV-02)
  4. Tuesday 2026-12-15 10:00-10:30 - Dr. Priya Raman (PRV-02)
  5. Tuesday 2026-12-15 10:15-10:45 - Dr. Priya Raman (PRV-02)
Providers searched: PRV-02, PRV-03.


Question: Can patient PT-1042 see PRV-01 for a follow-up on 2026-12-15 at 09:00?
  step 1: check_booking({"provider_id": "PRV-01", "patient_id": "PT-1042", "visit_type": "follow_up", "start": "2026-12-15T09:00:00"}) -> ok

PT-1042 with PRV-01, follow_up on 2026-12-15 09:00-09:30: NOT bookable (1 reason(s)):
  - [patient_conflict] PT-1042 already has an overlapping appointment: APT-5015 with PRV-05 on 2026-12-15 08:45-09:15.


Question: Book patient PT-1077 with PRV-02 for a follow-up on 2026-12-15 at 10:30.
  step 1: check_booking({"provider_id": "PRV-02", "patient_id": "PT-1077", "visit_type": "follow_up", "start": "2026-12-15T10:30:00"}) -> ok
  step 2: book_appointment({"provider_id": "PRV-02", "patient_id": "PT-1077", "visit_type": "follow_up", "start": "2026-12-15T10:30:00", "note": "Booked by the scheduling agent after a clean booking check."}) -> rejected

PT-1077 with PRV-02, follow_up on 2026-12-15 10:30-11:00: bookable - no conflicts found.
Booking was NOT done: it needs human approval.
```

## How it works

- **Algorithms decide; the LLM only plans and explains.** Free time, slots and booking checks come
  from plain Python in `scheduling.py`, so the same question always gets the same answer.
- **Interval arithmetic.** Free time = working blocks minus merged busy intervals (two-pointer
  sweep). Cancelled appointments are ignored, so their time is free again.
- **K-way merge.** `heapq.merge` combines each provider's lazy, time-sorted slot stream and
  `itertools.islice` stops after the first few slots, so later days are never computed.
- **Tools are the only way to touch data.** Five tools with Pydantic-validated arguments.
- **Human in the loop.** `book_appointment` runs only when a person approves it, re-checks the slot
  at that moment and writes an auditable JSON file to `outbox/`.
- **Two "brains", one loop.** An offline rule-based planner runs without an API key; an OpenAI
  adapter uses a real model. Both plug into the same framework-free agent loop.
- **Deterministic time.** A fixed clinic "now" (`2026-12-14 08:00`) replaces the real clock.

```mermaid
flowchart LR
    Q([Front-desk question]) --> A[Agent loop]
    A <--> L{{LLM - offline planner or OpenAI}}
    A --> T[Validated tools]
    T --> S[scheduling.py - intervals, k-way merge, checks]
    S --> D[(Schedule data)]
    T --> H{Human approval}
    H -->|yes| O[/outbox JSON/]
```

## Quick start

Requires Python 3.11 or newer.

```powershell
# Windows PowerShell
git clone https://github.com/guptaarya16-alt/healthcare-clinic-appointment-scheduling-ai-agent.git
cd healthcare-clinic-appointment-scheduling-ai-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
scheduling-agent demo
```

```bash
# macOS / Linux
git clone https://github.com/guptaarya16-alt/healthcare-clinic-appointment-scheduling-ai-agent.git
cd healthcare-clinic-appointment-scheduling-ai-agent
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
scheduling-agent demo
```

Ask your own questions. You are prompted before any booking; `--approve` approves automatically:

```bash
scheduling-agent ask "Show the schedule of PRV-02 on 2026-12-15"
scheduling-agent ask "Book patient PT-1077 with PRV-02 for a follow-up on 2026-12-15 at 10:30"
scheduling-agent --approve ask "Book patient PT-1077 with PRV-02 for a follow-up on 2026-12-15 at 10:30"
scheduling-agent --verbose ask "Find the earliest new patient visit with cardiology"
```

## Use a real LLM (optional)

```bash
pip install -e ".[llm]"
export OPENAI_API_KEY="..."        # PowerShell: $env:OPENAI_API_KEY = "..."
export OPENAI_MODEL="gpt-4.1-mini" # optional
scheduling-agent --llm openai ask "When can PT-1077 see a dermatologist this week?"
```

`OPENAI_BASE_URL` can point the client at any OpenAI-compatible endpoint (for example Azure
OpenAI). Keys are read from environment variables only and never stored in the repository.

## Project structure

```text
src/scheduling_agent/
  models.py      Pydantic records: ClinicConfig, Provider, VisitTypeRule, WorkingHours, TimeOff,
                 Appointment, Violation; Specialty / VisitType / ViolationCode enums
  data.py        CSV/JSON loading with row-level validation; in-memory ScheduleStore
  scheduling.py  Interval merge/subtract, slot grid, k-way merge of slots, booking checks
  tools.py       Five agent tools with typed inputs; book_appointment needs approval
  planner.py     Offline rule-based planner (works without an API key)
  agent.py       Generic tool-calling loop: validation, approval gate, step limit, trace
  llm.py         LLM protocol, OpenAI adapter, offline base class
  cli.py         scheduling-agent ask / demo
data/            Synthetic clinic settings, providers, visit types, hours, time off, appointments
tests/           88 pytest tests
docs/            Business problem, architecture, tech stack and interview guide
```

## Testing

```bash
pytest --cov=scheduling_agent
```

88 tests cover interval edge cases (adjacent, nested, touching, empty), slot alignment, the lunch
gap, cancelled appointments, k-way merge ordering with provider tie-break and limits, every
violation type, booking side effects (a second identical booking is refused), approval rejection,
every planted data scenario, the agent loop (scripted fake LLM), the OpenAI adapter (fake client)
and the CLI. GitHub Actions runs Ruff and the tests on Python 3.11, 3.12 and 3.13.

## Documentation

- [Business problem](docs/BUSINESS_PROBLEM.md) - who has the problem, why it matters and how the agent helps
- [Architecture](docs/ARCHITECTURE.md) - design, data model, algorithms and key decisions
- [Tech stack](docs/TECH_STACK.md) - every technology used and why it was chosen
- [Interview questions](docs/INTERVIEW_QUESTIONS.md) - questions, model answers and coding practice for this project

## License

MIT - see [LICENSE](LICENSE).
