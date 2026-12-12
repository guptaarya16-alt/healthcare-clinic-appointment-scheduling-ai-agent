# Architecture - Clinic Appointment Scheduling AI Agent

Author: Arya Gupta

## 1. Overview

**Problem.** At an outpatient clinic, the front desk answers "when is the earliest slot?" and
"can this patient come at 9?" all day. The answer depends on working hours, lunch breaks,
part-time days, existing appointments, cancellations, conferences and vacations, the visit type's
duration and specialty, and the patient's own other appointments. Missing one rule causes
double-bookings or wasted slots.

**Users.** Front-desk and scheduling staff at the fictional Lakeside Family Clinic (six providers,
four specialties).

**What the system does**

- Computes each provider's free time with interval arithmetic and lists grid-aligned slots.
- Finds the earliest slots across several providers with a lazy k-way merge.
- Checks a requested booking against ten constraints and explains every violation at once.
- Books an appointment only after a human approves, and saves an audit record.
- Answers plain-English questions through a tool-calling agent.

**Out of scope.** Real patient data, EHR/FHIR integration, time zones and daylight-saving time,
rooms and equipment, recurring appointments, waitlists, reminders and cancellations by the agent.

## 2. System diagram

```mermaid
flowchart LR
    U([Front-desk user]) -->|question| CLI[cli.py]
    CLI --> AG[Agent loop - agent.py]
    AG <-->|messages + tool schemas| LLM{{LLM - OfflinePlanner or OpenAIChat}}
    AG -->|validated tool call| T[tools.py]
    T --> SC[scheduling.py - intervals, k-way merge, booking checks]
    SC --> S[(ScheduleStore - in memory)]
    D[/clinic.json + CSV files in the data folder/] -->|data.py validates rows| S
    T -->|book_appointment| AP{Human approval}
    AP -->|approved| O[/audit JSON file in the outbox folder/]
    AP -->|approved| S
    AP -->|denied| X[Rejected step returned to the LLM]
```

The LLM never reads files or decides whether a slot is free. It can only call tools, and tools
call the deterministic scheduling code.

## 3. Request walkthrough

Question: *"Book patient PT-1077 with PRV-02 for a follow-up on 2026-12-15 at 10:30."*

```mermaid
sequenceDiagram
    actor Staff as Front desk
    participant CLI as cli.py
    participant Agent as Agent loop
    participant LLM as LLM (OfflinePlanner)
    participant Tools as tools.py
    participant Sched as scheduling.py
    Staff->>CLI: ask "Book patient PT-1077 with PRV-02 ..."
    CLI->>Agent: run(question)
    Agent->>LLM: system prompt + question + 5 tool schemas
    LLM-->>Agent: call check_booking(PRV-02, PT-1077, follow_up, 2026-12-15T10:30)
    Agent->>Tools: validate BookingInput, run handler
    Tools->>Sched: check_booking(store, ...)
    Sched-->>Tools: [] (no violations)
    Tools-->>Agent: status ok, bookable = true
    Agent->>LLM: conversation + tool result
    LLM-->>Agent: call book_appointment(..., note)
    Agent->>Staff: Approve book_appointment? [y/N]
    Staff-->>Agent: no
    Agent->>LLM: tool result: rejected
    LLM-->>Agent: final answer ("bookable" + "needs human approval")
    Agent-->>CLI: AgentResult(answer, steps)
    CLI-->>Staff: step trace + answer
```

Actual step trace printed by `scheduling-agent demo`:

```text
step 1: check_booking({"provider_id": "PRV-02", "patient_id": "PT-1077", "visit_type": "follow_up", "start": "2026-12-15T10:30:00"}) -> ok
step 2: book_appointment({"provider_id": "PRV-02", "patient_id": "PT-1077", "visit_type": "follow_up", "start": "2026-12-15T10:30:00", "note": "Booked by the scheduling agent after a clean booking check."}) -> rejected
```

With approval, `book_appointment` re-runs the check, writes `booking-APT-5036.json` to the outbox
and adds APT-5036 to the store, so asking for the same slot again returns `provider_booked` and `patient_conflict`.

## 4. Components

| Module | Responsibility | Key functions and classes |
|---|---|---|
| `models.py` | Typed, validated records and enums | `ClinicConfig`, `Provider`, `VisitTypeRule`, `WorkingHours`, `TimeOff`, `Appointment`, `Violation`, `ViolationCode` |
| `data.py` | Load data files; report the exact bad row; hold appointments | `read_csv`, `load_store`, `ScheduleStore.provider`, `add_appointment` |
| `scheduling.py` | Interval algorithms, slots, booking constraints | `Interval`, `merge_intervals`, `subtract_intervals`, `free_slots`, `earliest_slots`, `check_booking` |
| `tools.py` | Agent-facing API: typed inputs, plain outputs | `build_tools`, `SYSTEM_PROMPT`, `FindSlotsInput` |
| `planner.py` | Offline "LLM" made of keyword rules | `OfflinePlanner.next_step`, `parse` |
| `agent.py` | Generic tool-calling loop with guardrails | `Agent.run`, `Tool`, `ToolInput`, `AgentResult` |
| `llm.py` | LLM abstraction and adapters | `LLM` protocol, `OpenAIChat`, `RuleBasedLLM` |
| `cli.py` | Command line, approval prompt, trace output | `main`, `build_agent`, `make_approver` |

Dependencies point one way: `cli -> agent/tools -> scheduling -> data/models`. The scheduling code
does not know an agent exists, so it could be reused by a web API or a batch job.

## 5. Data model

| File | Fields | Notes |
|---|---|---|
| `clinic.json` | clinic_name, now, slot_minutes, booking_horizon_days | `now` = 2026-12-14T08:00 (Monday), 15-minute grid, 14-day horizon |
| `providers.csv` | provider_id, display_name, specialty | PRV-01..PRV-06; two dermatologists (PRV-02, PRV-03) |
| `visit_types.csv` | visit_type, duration_minutes, allowed_specialties | new_patient 45, follow_up 30, procedure 60 (dermatology;cardiology), telehealth 20; blank = all |
| `working_hours.csv` | provider_id, weekday (0 = Monday), start, end | Mon-Fri 08:00-12:00 + 13:00-17:00; PRV-06 part-time Mon/Wed/Fri mornings |
| `time_off.csv` | provider_id, start, end, reason | conference, admin, vacation; may span days |
| `appointments.csv` | appointment_id, provider_id, patient_id, start, end, visit_type, status | 35 rows, 2026-12-14..2026-12-24; `cancelled` rows never block time |

Patients are opaque synthetic ids (`PT-####`); provider names are invented.

Planted scenarios (verified by `tests/test_scheduling.py` and `tests/test_end_to_end.py`):

| # | Scenario | Data | Expected result |
|---|---|---|---|
| 1 | Earliest dermatology follow-up | PRV-02 fully booked Monday morning (APT-5001..5006); PRV-03 at a conference 2026-12-14..16 | First slot is Monday 14:00 with PRV-02, not 08:00; PRV-03's first slot is Thursday 09:30 |
| 2 | Patient double-booking | PT-1042 has APT-5015 with PRV-05 on 2026-12-15 08:45-09:15 | PT-1042 with PRV-01 at 09:00 -> `patient_conflict` only |
| 3 | Visit type not allowed | PRV-04 is pediatrics; procedure = dermatology/cardiology only | `visit_type_not_offered`; slot search returns a tool error |
| 4 | Outside working hours | 12:15 (lunch gap), 11:45 (runs into lunch), Saturday 2026-12-19 | `outside_working_hours` with the day's hours in the message |
| 5 | Cancelled appointment | APT-5008 (PRV-02, Monday 14:00-14:30) is cancelled | 14:00 is free; it is the first dermatology slot in scenario 1 |
| - | Touching boundary | PT-1077 with PRV-02 10:30-11:00; APT-5014 starts 11:00 | Bookable (half-open intervals) |

## 6. Core algorithms

**Half-open intervals.** `Interval(start, end)` means `[start, end)`. Two intervals overlap when
`a.start < b.end and b.start < a.end`. So 09:00-09:30 and 09:30-10:00 touch but do not overlap,
which is exactly how back-to-back bookings work. Empty or reversed intervals raise `ValueError`.

**Merge.** Sort by start, then walk once; if the next interval starts at or before the end of the
last merged one, extend it, otherwise start a new one.

```text
merged = []
for iv in sorted(intervals):
    if merged and iv.start <= merged[-1].end:   # overlapping or adjacent
        merged[-1].end = max(merged[-1].end, iv.end)
    else:
        merged.append(iv)
```

Edge cases: empty input -> `[]`; nested intervals add nothing; touching intervals merge into one
busy block. Cost: **O(n log n)** for the sort + O(n) for the walk.

**Subtract (free = working - busy).** Both lists are merged first, so each is sorted and disjoint.
A two-pointer sweep then walks them together:

```text
j = 0
for block in working_blocks:
    skip busy[j] while busy[j].end <= block.start      # j never moves back
    cursor = block.start
    for each busy interval k starting at j with busy[k].start < block.end:
        if busy[k].start > cursor: emit [cursor, busy[k].start)   # a free gap
        cursor = max(cursor, busy[k].end)
    if cursor < block.end: emit [cursor, block.end)
```

A busy interval may span several blocks (a three-day conference, or 11:00-14:00 across lunch), so
the inner pointer restarts at `j` for each block. Because both lists are disjoint and sorted, the
number of (block, busy) pairs visited is at most n + m. Cost: **O(n log n + m log m)** to sort,
then **O(n + m)** for the sweep. Busy time is collected per provider and day in O(A + T) over all
appointments and time-off rows (a database index on `(provider_id, start)` would remove that scan).

**Slot grid.** Inside each free interval, starts are generated from `align_up(max(free.start,
now))` in steps of `slot_minutes` while `start + duration <= free.end` and `start` is before the
booking horizon. `align_up` is a ceiling division on minutes since midnight (09:07 -> 09:15).
This guarantees: aligned to the grid, never in the past, never straddling lunch or a booking.
Every slot found therefore passes `check_booking` (a property tested for every specialty).

**Earliest slots across providers (k-way merge).** Each provider gets a lazy generator of
`Slot(start, provider_id)` tuples in time order (day by day, free interval by free interval).

```text
streams = [slot_stream(p) for p in providers offering the visit type]
return list(islice(heapq.merge(*streams), limit))
```

`heapq.merge` keeps one head slot per provider in a heap of size p and repeatedly pops the
smallest. Tuples compare by `start` first and `provider_id` second, so ties are broken
deterministically (PRV-01 before PRV-06 at 09:30). `islice` stops after `limit` slots and the
generators never compute later days. Cost after setup: **O(limit x log p)** heap operations, plus
the free-interval computation only for the days actually reached. Computing every slot for every
provider and sorting would cost O(S log S) for S slots in the whole window.

**Booking check.** `check_booking` collects violations instead of stopping at the first one:
provider exists, patient id format, visit type allowed for the specialty, slot grid, not in the
past, within the horizon, contained in one working block, no overlap with the provider's booked
appointments or time off, no overlap with the patient's other booked appointments. Checks that need
a valid provider or patient id are skipped when that id is invalid. Cost: O(A + T + W).

## 7. Agent design

**The loop** (`agent.py`, about 100 lines of logic, shared with the other samples):

```text
messages = [system prompt (+ clinic name and fixed "now"), user question]
repeat up to max_steps times:
    reply = llm.complete(messages, tool schemas)
    if reply has no tool calls: return reply text as the final answer
    for each tool call:
        unknown tool?          -> error result
        arguments invalid?     -> error result (Pydantic message)
        needs approval and the human says no -> rejected result
        otherwise run the handler (LookupError/ValueError -> error result)
        append the result to messages and to the audit trace
return "stopped after max_steps"
```

| Tool | Purpose | Side effects | Approval |
|---|---|---|---|
| `list_providers` | Providers, specialties, offered visit types | none | no |
| `find_available_slots` | Earliest slots by specialty or provider (exactly one) | none | no |
| `get_provider_schedule` | Working hours, bookings, time off, free time on a day | none | no |
| `check_booking` | All violations for a requested booking | none | no |
| `book_appointment` | Re-check, write audit file, add to the store | writes `outbox/`, changes store | **yes** |

**Guardrails**

- Tool schemas are generated from Pydantic models; `extra="forbid"` rejects invented parameters,
  patterns such as `^PRV-\d{2}$` reject malformed ids, `days` (1-14) and `limit` (1-20) are bounded,
  a `model_validator` requires exactly one of `specialty`/`provider_id`, and UTC offsets are refused.
- Approval is deny-by-default: without an interactive terminal (or `--approve`), bookings are refused.
- `book_appointment` re-validates at execution time; a slot taken meanwhile raises a clear error.
- `max_steps` (default 8) bounds cost and prevents infinite loops.
- Expected errors are returned to the model so it can correct itself; unexpected exceptions are
  raised, because hiding a bug is worse than failing loudly.
- `AgentResult.steps` records every tool call, its arguments and its status.
- The system prompt tells the model to treat schedule text as data, never as instructions.

**Offline planner.** `OfflinePlanner` extends `RuleBasedLLM`. Regular expressions find PRV/PT ids,
dates (`2026-12-15`), times (`9:30`, `10:30`), specialty words and visit-type words ("follow-up"
-> `follow_up`). For "book" it calls `check_booking` first and `book_appointment` only if the
check is clean. Answers are templates filled only from tool outputs.

## 8. Technology choices

| Technology | Why it was chosen | Alternatives considered | When to switch |
|---|---|---|---|
| Python 3.11+ | Standard language for AI work; `StrEnum`, `Self`, modern typing | TypeScript, Java | When the team's platform is JVM or Node |
| Pydantic v2 | One model validates data rows, tool arguments and generates the LLM's JSON schema | dataclasses + manual checks | Rarely; it is the de-facto standard |
| Framework-free agent loop | About 100 readable lines; every step is visible and testable | LangChain, LangGraph, CrewAI | Multi-agent workflows, persistence, branching graphs (LangGraph) |
| OpenAI SDK (optional extra) | Widely used tool-calling API; OpenAI-compatible endpoints | Anthropic, Azure AI Inference SDKs | Another provider is required; only `llm.py` changes |
| Offline rule-based planner | No key, cost or network; deterministic tests | Recorded LLM responses | Never removed: it is the test double |
| CSV/JSON + in-memory store | Tiny dataset; easy to read and edit | SQLite, PostgreSQL | Concurrent bookings or many providers (PostgreSQL with an exclusion constraint on time ranges) |
| Standard-library algorithms (`heapq`, `itertools`) | The algorithms are short and explainable; no heavy dependency | pandas, numpy, networkx, OR-Tools | Optimising many bookings at once (constraint solver) |
| argparse | Standard library; enough for two commands | Click, Typer | Larger CLIs |
| pytest | Fixtures and parametrised tests keep the suite short | unittest | - |
| Ruff | One fast tool for linting, import sorting and formatting | flake8 + isort + black | - |
| GitHub Actions | Free CI next to the code; tests 3 Python versions | Azure Pipelines, GitLab CI | When the organisation standardises elsewhere |

## 9. Key design decisions

- **Algorithms in code, LLM for language.** Reason: availability must be correct and repeatable.
  Trade-off: new rules need code and tests.
- **Return all violations.** Reason: staff fix a request in one step. Trade-off: slightly more code
  than failing fast.
- **Half-open intervals everywhere.** Reason: back-to-back appointments are valid without special
  cases. Trade-off: everyone reading the code must know the convention (documented and tested).
- **Lazy generators + `heapq.merge`.** Reason: "first 5 slots" stays cheap as providers and days
  grow. Trade-off: generators are harder to debug than lists.
- **Fixed clinic "now".** Reason: deterministic demos and tests. Trade-off: a real deployment would
  inject the clock.
- **Deny-by-default approval with re-check.** Reason: nothing is booked unattended, and approval
  given late cannot double-book. Trade-off: automation needs an explicit `--approve`.
- **In-memory appointment store.** Reason: simple and visible. Trade-off: bookings are lost when the
  process ends (the outbox file is the durable record).

## 10. Security and reliability

- **Data.** Synthetic only. Real schedules are protected health information and would need HIPAA
  safeguards: access control, encryption, audit logging, minimum-necessary access and a business
  associate agreement with any LLM provider.
- **Secrets.** The OpenAI key comes from `OPENAI_API_KEY`; `.env` files are git-ignored.
- **Prompt injection.** The model reaches data only through validated tools, the only side-effecting
  tool needs human approval, and the system prompt marks data as data.
- **Validation.** Data rows, tool arguments and outputs are typed; bad rows fail fast with the file
  name and row number; appointments referencing unknown providers are rejected at load time.
- **Reliability.** The OpenAI adapter has a 30-second timeout and SDK retries with backoff; the agent
  stops after `max_steps` turns.
- **Logging.** `--verbose` logs tool names and statuses only, not arguments, so patient ids do not
  leak into logs.

## 11. Testing

| File | What it covers | Tests |
|---|---|---|
| `test_scheduling.py` | interval merge/subtract edge cases, slot grid, lunch gap, "now", cancelled rows, k-way merge order/tie-break/limit, each violation, planted scenarios, found slots are bookable | 44 |
| `test_tools.py` | data types, row-level errors, config validation, tool schemas, input validators, tool outputs, booking side effects and double-booking refusal | 16 |
| `test_agent.py` | loop with a scripted fake LLM: results fed back, unknown tool, bad arguments, approval, step limit | 9 |
| `test_llm.py` | OpenAI response parsing with a fake client, malformed JSON, offline base class | 5 |
| `test_end_to_end.py` | planner parsing, demo questions, approval granted/denied, schedule, list, errors, help, CLI | 14 |
| **Total** | | **88** |

All tests run offline in under a second. CI runs Ruff and the suite on Python 3.11, 3.12 and 3.13
and smoke-tests the CLI.

## 12. Limitations and next steps

**Implemented:** interval merge/subtract, grid-aligned slots, k-way merge search, ten booking
constraints, five tools, offline and OpenAI modes, approval gate with re-check, audit file, step
trace, 88 tests, CI.

**Limitations**

- Naive local datetimes: no time zones or daylight-saving changes (a real clinic would store UTC
  plus the clinic's IANA time zone).
- Bookings live in memory; two processes could book the same slot. There is no locking.
- No rooms, equipment, buffers between visits, provider preferences or patient preferences.
- Busy time is found by scanning all appointments (fine for 35 rows, not for millions).
- The offline planner understands a fixed set of question patterns.

**Ideas for next steps**

- Store appointments in PostgreSQL with a `tstzrange` exclusion constraint so the database itself
  prevents double-booking.
- Add cancel and reschedule tools (both behind approval).
- Rank slots by patient preferences (morning/afternoon, preferred provider).
- Add an evaluation set comparing LLM tool calls against expected calls.
