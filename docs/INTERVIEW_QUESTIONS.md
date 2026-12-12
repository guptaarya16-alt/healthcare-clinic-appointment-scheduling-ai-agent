# Interview Questions - Clinic Appointment Scheduling AI Agent

Author: Arya Gupta

How to use this guide: practise the answers aloud until you can say them without reading. Run
`scheduling-agent demo` and the tests before an interview so the numbers are fresh, and open each
file mentioned in an answer so you can point to the exact function. Only claim what is true for
you: before the interview, do the hand checks quoted in the answers yourself (see Q35).

## 1. Elevator pitch (30 seconds)

"I built a small tool-calling AI agent for the front desk of a fictional outpatient clinic with six
providers in four specialties. Staff ask in plain English, like 'find the earliest dermatology
follow-up' or 'can this patient come at 9?'. The agent calls validated tools, and the tools use
plain Python interval algorithms to compute free time, find the earliest slots across providers
with a k-way merge, and list every reason a time is not bookable. A booking happens only after a
human approves, and it is re-checked at that moment. It runs offline without an API key, has 88
tests, and CI runs on Python 3.11 to 3.13."

## 2. Two-minute walkthrough

"There are four layers. At the bottom, `models.py` defines Pydantic records such as `Provider` and
`Appointment`, and `data.py` loads `data/` into an in-memory `ScheduleStore`, validating every row.

The core is `scheduling.py`. Every time range is a half-open interval. Free time is the working
blocks minus the merged busy intervals - booked appointments and time off; cancelled appointments
are ignored. `free_slots` is a generator that yields 15-minute grid starts where the whole visit
fits. `earliest_slots` merges each provider's slot stream with `heapq.merge` and stops early with
`itertools.islice`. `check_booking` checks ten rules and returns all violations at once.

`tools.py` exposes five tools, each with a Pydantic input model that also generates the JSON schema
the LLM sees. `agent.py` is a small framework-free loop: it sends the conversation and schemas to
the LLM, validates and runs the requested tools, asks a human before `book_appointment`, and stops
after at most eight model turns. The 'LLM' is the offline planner in `planner.py` or the OpenAI
adapter in `llm.py`. `cli.py` wires it together and prints the step trace."

## 3. Live demo script

Commands from the README, run from the repository folder inside a virtual environment:

```powershell
pip install -e ".[dev]"
pytest
scheduling-agent demo
scheduling-agent ask "Show the schedule of PRV-02 on 2026-12-15"
scheduling-agent --approve ask "Book patient PT-1077 with PRV-02 for a follow-up on 2026-12-15 at 10:30"
scheduling-agent --verbose ask "Find the earliest new patient visit with cardiology"
```

What to point out:

1. **`pytest`** - 88 tests pass in about a second, fully offline.
2. **Demo question 1** - the earliest dermatology follow-up is Monday 14:00 with PRV-02, not 08:00.
   In `data/appointments.csv`, PRV-02's Monday morning is full (APT-5001 to APT-5006) and 14:00 is
   free only because APT-5008 is `cancelled`; PRV-03 is at a conference (`data/time_off.csv`).
3. **Demo question 2** - `patient_conflict`: PT-1042 already has APT-5015 with PRV-05 at
   08:45-09:15. The patient check covers every provider.
4. **Demo question 3** - `check_booking -> ok`, then `book_appointment -> rejected`: nobody
   approved, so nothing was written.
5. **Schedule of PRV-02** - working hours, three bookings and the free intervals
   `09:30-11:00, 11:45-12:00, 13:00-17:00` (`free_intervals` in action).
6. **`--approve`** - the answer says `Booked APT-5036`; open `outbox/booking-APT-5036.json` to show
   the audit record with the `note` and `booked_at`.
7. **`--verbose`** - the log shows `turn 1: find_available_slots -> ok`: tool name and status
   only, never the arguments, so patient ids stay out of logs.

## 4. Questions and answers

### 4.1 Business and product

**Q1. What problem does this project solve, and for whom?**

**Answer:** It helps front-desk staff answer "when is the earliest slot?" and "can this patient come
at this time?". The answer depends on working hours, lunch, bookings, cancellations, time off, visit
length, specialty rules, a 14-day horizon and the patient's other visits, which is error-prone by
hand. Providers get fewer conflicts, and managers get an audit file for every approved booking.

**Q2. Why return every violation instead of the first one?**

**Answer:** If staff learn about one problem at a time, they fix it and hit the next one.
`check_booking` in `scheduling.py` collects all violations, so the request is fixed in one step.
`test_all_violations_are_returned_together` books a pediatric procedure on a Saturday at 12:10 with
a bad patient id and gets four codes. Checks that need a valid id are skipped when it is invalid.

**Q3. Why does a human approve bookings?**

**Answer:** A booking affects a real patient and provider, so a person should be accountable.
Reading is safe, changing is not, so only `book_appointment` has `requires_approval=True`. The
default approver is `deny_all`, and the CLI only prompts in an interactive terminal. Because
approval can arrive late, the tool re-checks every rule before it writes anything.

**Q4. How would you measure whether this helps a real clinic?**

**Answer:** I measured nothing, because the data is synthetic. In a pilot I would track time from
request to confirmed slot, double-bookings, the share of provider time booked, how often cancelled
slots are re-booked and how often staff approve the agent's suggestions.

### 4.2 Architecture and design

**Q5. Walk me through the modules and the direction of dependencies.**

**Answer:** `models.py` has records and enums, `data.py` the loader, `scheduling.py` the
algorithms, `tools.py` the tools, `agent.py` the loop, `llm.py` and `planner.py` the LLMs, and
`cli.py` wires it all. Dependencies point one way: `cli -> agent/tools -> scheduling -> data/models`.
The scheduling code does not know an agent exists, so a web API could reuse it.

**Q6. Why keep the scheduling logic separate from the LLM?**

**Answer:** Availability must be correct and repeatable, and plain Python gives the same answer
every time. An LLM doing the arithmetic could miss a lunch break or invent a slot. Separation also
makes unit tests easy: `tests/test_scheduling.py` has 44 tests that never touch the agent. The
LLM's job is only to choose tools and phrase the answer.

**Q7. Why a fixed clinic "now" instead of the real clock?**

**Answer:** `data/clinic.json` sets `now` to `2026-12-14T08:00`, a Monday. `free_slots` and
`check_booking` use it for "not in the past" and the 14-day `horizon_end`, so output is the same on
any day. `build_agent` in `cli.py` puts it in the system prompt so a real LLM knows "today". Only
the `booked_at` audit time uses the real clock; in production I would inject a clock object.

**Q8. How does data get from the files into the algorithms, and what about bad rows?**

**Answer:** `load_store` in `data.py` validates `clinic.json` with `ClinicConfig` and each CSV with
`read_csv`, which uses `csv.DictReader`, turns blank cells into `None` and validates each row with
a Pydantic model. A bad row raises `ValueError` with file and row, such as `appointments.csv row 2`,
and unknown provider ids are rejected, so bad data fails at start-up, not as a wrong slot later.

**Q9. Why an in-memory store, and what are the consequences?**

**Answer:** With 6 providers and 35 appointments, a dataclass with dictionaries is the simplest
thing that works, and `add_appointment` blocks a booked slot at once within the process. But
bookings are not written back to the CSV, so they are lost when the process ends (the outbox JSON
is the durable record), and with no locking two processes could book the same slot.

### 4.3 AI agent and LLM

**Q10. How does tool calling work here, and where do the JSON schemas come from?**

**Answer:** Each `Tool` in `agent.py` has a name, description, Pydantic input model and handler.
`Tool.schema()` returns the OpenAI function-tool format, and `parameters` is just
`input_model.model_json_schema()`. The model replies with a tool name and JSON arguments; the agent
validates them with the same model and runs the handler. `ToolInput` uses `extra="forbid"`, so the
schema says `additionalProperties: false` and invented parameters are rejected.

**Q11. How does the offline planner work?**

**Answer:** `OfflinePlanner` in `planner.py` extends `RuleBasedLLM`, which speaks the same message
format as a real model. `parse` uses regular expressions to find the first PRV id, PT id, date,
time, specialty and visit type ("follow-up" becomes `follow_up`). Intents are checked in order:
book, check, schedule, find, list, otherwise help. For "book" it calls `check_booking` first and
`book_appointment` only if the check is clean; if details are missing, it asks instead of guessing.

**Q12. How do you prevent invented availability or numbers?**

**Answer:** The LLM never computes availability: every slot, time and id comes from a tool backed by
`scheduling.py`, and offline answers are templates filled from tool outputs. The system prompt in
`tools.py` says to use only tool results, but a prompt is not a guarantee. The real safety nets are
the step trace and the re-check in `book_appointment`, so a wrong claim cannot become a booking.

**Q13. Explain the approval gate.**

**Answer:** In `Agent._execute`, after validating the arguments, the agent checks
`tool.requires_approval`; if the approver returns `False`, the step is `rejected` and the handler
never runs. `make_approver` in `cli.py` returns auto-approve for `--approve`, an `Approve? [y/N]`
prompt in a terminal, and `deny_all` otherwise. If approved, `book_appointment` re-checks, writes
the outbox file, then adds the appointment. `test_booking_is_blocked_without_approval` checks this.

**Q14. Why is there a step limit?**

**Answer:** A confused model could call tools forever, costing money and never answering. `Agent`
takes `max_steps` (default 8) and counts model turns. At the limit, `run` returns an `AgentResult`
with `stop_reason="max_steps"` and a clear message. `test_step_limit_stops_a_looping_model` uses a
scripted LLM that always calls a tool and checks that the run stops after three turns.

**Q15. How do you defend against prompt injection?**

**Answer:** Prompt injection is text that tries to give the model new instructions. Here the model
acts only through five tools with strict schemas, such as `^PRV-\d{2}$` and bounded `days`, and the
only side-effecting tool needs a human yes. The system prompt says schedule text is data, never
instructions, and the booking is re-checked in code, so a tricked model cannot create a conflict.

**Q16. How would you switch to another LLM provider?**

**Answer:** The agent depends only on the `LLM` protocol in `llm.py`: one method,
`complete(messages, tools) -> LLMReply`. For an OpenAI-compatible endpoint I just set
`OPENAI_BASE_URL` (and `OPENAI_MODEL`). For a different API I would write one adapter returning
`LLMReply` and `ToolCall`; the agent and tools stay the same, and `test_llm.py` shows how to test it.

### 4.4 Algorithms and data structures

**Q17. Why half-open intervals?**

**Answer:** `Interval(start, end)` means `[start, end)`: start included, end excluded. Two intervals
overlap when `a.start < b.end and b.start < a.end`, so 10:30-11:00 and 11:00-11:45 touch but do not
overlap - exactly how back-to-back appointments work, with no special case.
`test_booking_that_ends_when_the_next_one_starts_is_allowed` checks this. Empty or reversed
intervals raise `ValueError` in `__post_init__`.

**Q18. How does `merge_intervals` work, and what does it cost?**

**Answer:** It sorts by `(start, end)` (the dataclass has `order=True`) and walks once: if the next
interval starts at or before the end of the last merged one, it extends it with the larger end;
otherwise it starts a new one. Touching intervals merge too, because back-to-back appointments are
one busy block. Cost: O(n log n) for the sort plus O(n). Edge cases: empty input gives `[]`, and a
nested interval adds nothing.

**Q19. Explain the two-pointer sweep in `subtract_intervals`.**

**Answer:** Free time = working blocks minus busy time; both lists are merged first, so they are
sorted and disjoint. For each block, pointer `j` skips busy intervals that end at or before the
block start. A `cursor` starts at the block start; each overlapping busy interval emits the gap
before it and moves the cursor to its end. Pointer `k` restarts at `j` for each block because one
busy interval can cover several blocks (a three-day conference, or 11:00-14:00 across lunch).
After sorting, the sweep is O(n + m).

**Q20. How do you generate slots on the 15-minute grid?**

**Answer:** For each free interval, `free_slots` starts at `align_up(max(free.start, clinic.now),
15)` and steps by 15 minutes while `start + duration <= free.end` and `start` is before the horizon.
`align_up` is a ceiling division on the time since midnight, `-((midnight - moment) // slot)`, so
09:07 becomes 09:15 and 09:00 stays. Slots are therefore aligned, never in the past and never across
lunch or a booking; `test_every_found_slot_passes_the_booking_check` confirms every slot is bookable.

**Q21. How does `earliest_slots` find the first k slots across providers?**

**Answer:** Each provider gets a lazy generator of `Slot(start, provider_id)` named tuples in time
order. `heapq.merge` keeps one head slot per provider in a heap of size p and yields the smallest;
tuples compare by `start`, then `provider_id`, so a 09:30 tie puts PRV-01 before PRV-06.
`itertools.islice` stops after `limit` slots: O(limit x log p) heap work plus free-time work only
for days reached. Edge case: the merge needs a first slot from every provider, so PRV-03 (at a
conference) is computed until its first free day, Thursday.

**Q22. How does `check_booking` order its checks, and what does it cost?**

**Answer:** Unknown provider, patient id format, visit type allowed for the specialty, slot grid,
in the past or beyond the horizon (only one of the two), inside one working block, overlap with the
provider's bookings, overlap with each time-off row, and overlap with the patient's other bookings.
It scans appointments and time off once each: O(A + T + W), with W the day's working blocks. An
unknown visit type raises `LookupError`. A database index on provider and start would avoid scans.

### 4.5 Python and code quality

**Q23. How do you use Pydantic validation?**

**Answer:** Field constraints such as `pattern=PROVIDER_ID_PATTERN` and `ge=1, le=14` for `days`;
`field_validator` for rules like "`slot_minutes` must divide 60"; `model_validator(mode="after")`
for cross-field rules like "exactly one of specialty or provider_id" in `FindSlotsInput`.
`BookingInput` rejects UTC offsets, and its `patient_id` has no pattern on purpose, so
`check_booking` reports a bad id together with the other violations.

**Q24. Why frozen models and enums?**

**Answer:** `Record` in `models.py` uses `frozen=True`, so loaded data cannot be changed by
accident; `Interval`, `Tool`, `Step` and `ToolCall` are frozen dataclasses. Tests change "now" with
`model_copy(update=...)`, which builds a new object. `ScheduleStore` is mutable on purpose, because
bookings add appointments. `Specialty`, `VisitType` and `ViolationCode` are `StrEnum`s: a typo fails
validation, the allowed values appear in the tool schema, and they still serialise as plain strings.

**Q25. Where do you use closures and decorators?**

**Answer:** `build_tools(store, outbox)` defines the handlers inside the function, so each handler
"remembers" the store and outbox without globals, and tests build tools over a fresh store and a
temporary folder. `make_approver` returns the inner `ask_human` function. Decorators: `@dataclass`,
`@field_validator`, `@model_validator`, `@classmethod`, `@property`, `@cached_property` for the
working-hours index in `ScheduleStore`, and `@abstractmethod` in `RuleBasedLLM`.

**Q26. Where do you use generators, and why?**

**Answer:** `free_slots` and `_slot_stream` in `scheduling.py` `yield` one slot at a time, so
`earliest_slots` can take only the first few and never computes later days.
`ScheduleStore.active_appointments` returns a generator expression that skips cancelled rows
without building a list. The trade-off: generators run only when consumed, so they are harder to
debug than lists.

**Q27. What is your error-handling strategy?**

**Answer:** Expected problems become messages the model can react to: unknown tool, invalid
arguments (shortened by `_describe`), and `LookupError` or `ValueError` from a handler all become a
step with status `error`. Unexpected exceptions are not caught, because hiding a bug is worse than
failing loudly. Data errors fail at load time with file and row, and duplicate tool names raise in
`Agent.__init__`.

### 4.6 Testing and reliability

**Q28. What is tested?**

**Answer:** 88 tests in five files: 44 in `test_scheduling.py` (interval edge cases, slot grid,
lunch, "now", cancelled rows, merge order and limit, each violation, planted scenarios), 16 in
`test_tools.py` (loading, schemas, validators, tool outputs, booking side effects), 9 in
`test_agent.py`, 5 in `test_llm.py` and 14 in `test_end_to_end.py`. A local coverage run reported
97% of lines. `parametrize` makes each violation code one readable row.

**Q29. How do you test the agent without a real LLM?**

**Answer:** In `test_agent.py`, `ScriptedLLM` plays back pre-written replies and records each
conversation, so I can check that results are fed back, unknown tools and bad arguments become
errors, approval works and the step limit stops a loop. In `test_llm.py`, `FakeOpenAI` mimics the
part of the SDK that `OpenAIChat` uses. End-to-end tests use the real `OfflinePlanner`, tools and
data.

**Q30. How do you keep the tests deterministic?**

**Answer:** The clinic "now" is fixed in `clinic.json`. The `sample_store` fixture in `conftest.py`
loads a fresh copy of the data per test, because booking changes the store. Outbox files go to
pytest's `tmp_path`. No test uses the network, and the planner is rule-based. `booked_at` uses the
real clock, so no test asserts its value.

**Q31. What does CI do?**

**Answer:** `.github/workflows/ci.yml` runs on pushes to `main` and on pull requests, on Ubuntu,
for Python 3.11, 3.12 and 3.13. It installs `.[dev]`, runs `ruff check .` and
`ruff format --check .`, runs `pytest --cov=scheduling_agent`, and smoke-tests
`scheduling-agent demo`, with read-only permissions.

### 4.7 Scaling and next steps

**Q32. How would you prevent double-booking with many concurrent users?**

**Answer:** Today there is no locking. I would store appointments in PostgreSQL with a time-range
column and an exclusion constraint, so the database itself refuses overlapping bookings for one
provider, inside a transaction. `book_appointment` already re-checks before writing, so it would
turn a database conflict into a clear error. This is an idea, not implemented.

**Q33. How would you scale to hundreds of providers and months of data?**

**Answer:** The k-way merge already scales well: O(limit x log p) heap work, and generators compute
only the days reached. The weak point is `busy_intervals`, which scans all appointments and time
off for each provider and day, O(A + T). I would index appointments by provider and date, or query
a database with an index on provider and start. `ScheduleStore` keeps that change local.

**Q34. How would you add time zones?**

**Answer:** Today all datetimes are naive clinic-local times, and `BookingInput` rejects UTC offsets
so naive and aware values never mix. I would store times in UTC, keep the clinic's IANA time zone
name in `clinic.json`, and convert with `zoneinfo` at the edges. Working hours would be built per
day in local time, so daylight-saving days get the right length, with tests for those days.

### 4.8 Tough and behavioural questions

**Q35. Did you use AI tools to build this project?**

**Answer:** Yes, and I am open about it. I built this project with an AI coding assistant, which
generated much of the code and documentation from my requirements, and the commits carry a
"Co-authored-by: Copilot" trailer. What I own is the understanding and the checking: I read every
module, ran the tests and the demo, and verified key results myself. For example, I traced the first
demo answer by hand in `appointments.csv`: PRV-02's Monday is full except the cancelled 14:00 slot
and a 15-minute gap at 16:45, so 14:00 is the only follow-up slot. I also ran the booking with
`--approve`, opened `booking-APT-5036.json`, and confirmed that booking the same slot again fails.
I am happy to change something live, for example add a new visit type in `visit_types.csv`.

**Q36. What was the hardest part?**

**Answer:** Getting `subtract_intervals` right when a busy interval spans several working blocks. A
version that moves one pointer past every busy interval it uses would let a three-day conference
cut only the first block. The code lets `j` skip only intervals that end before the block and
restarts `k` at `j` for each block; `test_subtract_busy_interval_spanning_several_blocks` locks it in.

**Q37. What are the main limitations?**

**Answer:** Naive local times with no time zones or daylight saving. Bookings live in memory, the
CSV is not updated and there is no locking. No rooms, equipment, buffers or patient preferences.
Busy time is found by scanning all appointments. The offline planner understands only fixed
question patterns. And it is a learning project on synthetic data, not a clinical tool.

**Q38. What would you improve first?**

**Answer:** Durable, safe storage: a database with a constraint that prevents overlapping bookings,
because a scheduler that can double-book under concurrency is not usable in practice. Then cancel
and reschedule tools behind the same approval gate, and an evaluation set that compares a real
LLM's tool calls with the expected calls for typical front-desk questions.

**Q39. Why should a user trust the output?**

**Answer:** Every availability fact comes from deterministic, tested code, not from the model. The
step trace shows which tool produced each answer, and each violation message names the evidence,
such as the clashing appointment id and time. A property test checks that every slot the search
finds also passes the booking check. And nothing is booked without a human yes and a fresh re-check.

## 5. Live coding practice

All times are minutes since midnight (540 = 09:00) unless a `datetime` is used.

### Exercise 1 - Overlap check for half-open intervals

**Problem:** Write `overlaps(a, b)` for half-open intervals `[start, end)`. Touching intervals must
NOT overlap.

**Example:** `(540, 570)` and `(570, 600)` (09:00-09:30 and 09:30-10:00) -> `False`.

**Hints:** When do two intervals NOT overlap? One ends before or exactly when the other starts.

**Solution:**

```python
def overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    """Half-open [start, end): touching intervals do not overlap."""
    return a[0] < b[1] and b[0] < a[1]


assert not overlaps((540, 570), (570, 600))  # back to back
assert overlaps((540, 571), (570, 600))  # one minute too long
assert overlaps((480, 720), (570, 600)) and overlaps((570, 600), (480, 720))  # nested, both orders
assert not overlaps((480, 540), (570, 600))  # gap between them
```

**Complexity:** O(1) time and space.

**Common mistakes:** using `<=`, so back-to-back visits "overlap"; only checking whether one start
lies inside the other interval, which misses the nested case.

### Exercise 2 - Merge intervals

**Problem:** Given busy intervals in any order, return them sorted with overlapping or touching
intervals merged.

**Example:** `[(780, 840), (540, 600), (570, 660), (660, 690), (555, 585)]` ->
`[(540, 690), (780, 840)]` (09:00-11:30 and 13:00-14:00).

**Hints:** Sort first, then compare each interval only with the last merged one.

**Solution:**

```python
def merge(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:  # overlaps or touches
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


assert merge([(780, 840), (540, 600), (570, 660), (660, 690), (555, 585)]) == [
    (540, 690),
    (780, 840),
]
assert merge([]) == []
assert merge([(480, 720), (540, 600)]) == [(480, 720)]  # nested adds nothing
```

**Complexity:** O(n log n) for the sort plus O(n) for the walk; O(n) space for the result.

**Common mistakes:** forgetting to sort; setting the end to the new end instead of `max(...)`, so a
nested interval shrinks the block; using `<`, so touching intervals stay separate.

### Exercise 3 - Subtract busy intervals from working hours

**Problem:** Given working blocks and busy intervals, both already merged (sorted, disjoint - see
Exercise 2), return the free intervals. A busy interval may cover several blocks.

**Example:** working `[(480, 720), (780, 1020)]`, busy `[(660, 840), (960, 990)]` ->
`[(480, 660), (840, 960), (990, 1020)]`.

**Hints:** Keep a busy pointer that never moves back and a `cursor` inside the current block.
11:00-14:00 (660-840) cuts both blocks.

**Solution:**

```python
def subtract(blocks: list[tuple[int, int]], cuts: list[tuple[int, int]]) -> list[tuple[int, int]]:
    free: list[tuple[int, int]] = []
    j = 0
    for block_start, block_end in blocks:
        while j < len(cuts) and cuts[j][1] <= block_start:
            j += 1  # ends before this block: never relevant again
        cursor, k = block_start, j  # k restarts: one busy interval may cover several blocks
        while k < len(cuts) and cuts[k][0] < block_end:
            if cuts[k][0] > cursor:
                free.append((cursor, cuts[k][0]))
            cursor = max(cursor, cuts[k][1])
            k += 1
        if cursor < block_end:
            free.append((cursor, block_end))
    return free


working = [(480, 720), (780, 1020)]  # 08:00-12:00 and 13:00-17:00
assert subtract(working, [(660, 840), (960, 990)]) == [(480, 660), (840, 960), (990, 1020)]
assert subtract(working, []) == working and subtract([], [(540, 600)]) == []
assert subtract([(480, 720)], [(420, 480), (720, 780)]) == [(480, 720)]  # touching removes nothing
assert subtract([(480, 720)], [(420, 1080)]) == []  # busy all day
```

**Complexity:** O(n + m) time for the sweep (plus O(n log n + m log m) if the lists still need
merging); O(n + m) space for the result.

**Common mistakes:** moving the busy pointer past an interval that also covers the next block;
emitting empty intervals; forgetting the free tail after the last busy interval.

### Exercise 4 - First k slots across several sorted lists

**Problem:** Each provider has a time-sorted list of free start times. Return the first `k`
`(start, provider_id)` pairs across all providers, ties broken by provider id, lazily with
`heapq.merge` instead of sorting everything.

**Example:** PRV-06 at 08:30, 09:30, 10:00 and PRV-01 at 08:45, 09:30, 09:45, `k=4` ->
`[(08:30, PRV-06), (08:45, PRV-01), (09:30, PRV-01), (09:30, PRV-06)]`.

**Hints:** Make one generator of `(start, provider_id)` tuples per provider; tuples compare field
by field. `itertools.islice` stops after `k` items.

**Solution:**

```python
import heapq
from datetime import datetime
from itertools import islice


def stream(provider_id, starts, pulled):
    for start in starts:
        pulled.append(provider_id)  # records each pull to prove laziness
        yield (start, provider_id)


def earliest(slots: dict[str, list[datetime]], k: int, pulled: list[str]) -> list[tuple]:
    streams = [stream(pid, starts, pulled) for pid, starts in slots.items()]
    return list(islice(heapq.merge(*streams), k))


def at(hhmm: str) -> datetime:
    return datetime.fromisoformat(f"2026-12-14T{hhmm}")


slots = {
    "PRV-06": [at("08:30"), at("09:30"), at("10:00")],
    "PRV-01": [at("08:45"), at("09:30"), at("09:45")],
}
pulled: list[str] = []
assert earliest(slots, 4, pulled) == [
    (at("08:30"), "PRV-06"),
    (at("08:45"), "PRV-01"),
    (at("09:30"), "PRV-01"),  # tie at 09:30: PRV-01 sorts before PRV-06
    (at("09:30"), "PRV-06"),
]
assert len(pulled) < 6  # lazy: not every slot was generated
assert earliest(slots, 100, []) == sorted((s, pid) for pid, ss in slots.items() for s in ss)
```

**Complexity:** O(p) to start the heap for p providers, then O(k log p); O(p) extra space. Sorting
every slot would cost O(S log S) for S slots.

**Common mistakes:** unsorted input lists (`heapq.merge` assumes sorted inputs); calling `list()` on
the whole merge, which loses the laziness; writing `((s, pid) for s in starts)` inside a
comprehension, which reads `pid` late so every slot gets the last provider id - use a helper.

### Exercise 5 - Return every violated booking constraint

**Problem:** Write `check_booking(provider_id, patient_id, visit_type, start)` for a tiny clinic and
return ALL violated rule codes (empty = bookable). Skip provider checks for an unknown provider and
patient checks for an invalid patient id.

**Example:** PRV-04 (pediatrics), patient `bad-id`, `procedure`, Saturday 2026-12-19 12:10 ->
`["invalid_patient_id", "visit_type_not_offered", "off_slot_grid", "outside_working_hours"]`.

**Hints:** Compute the visit end first, append instead of returning early, and require the whole
visit to fit in ONE working block.

**Solution:**

```python
import re
from datetime import datetime, time, timedelta

NOW = datetime(2026, 12, 14, 8, 0)  # fixed clinic "now"; 14-day horizon
SPECIALTY = {"PRV-01": "family_medicine", "PRV-04": "pediatrics"}
DURATION = {"follow_up": 30, "procedure": 60}
ALLOWED = {"procedure": {"dermatology", "cardiology"}}  # missing = every specialty
HOURS = [(time(8), time(12)), (time(13), time(17))]  # Monday to Friday
BOOKED = [  # (provider_id, patient_id, start, end)
    ("PRV-05", "PT-1042", datetime(2026, 12, 15, 8, 45), datetime(2026, 12, 15, 9, 15)),
    ("PRV-01", "PT-1023", datetime(2026, 12, 15, 10, 0), datetime(2026, 12, 15, 10, 45)),
]


def check_booking(provider_id: str, patient_id: str, visit_type: str, start: datetime) -> list:
    end = start + timedelta(minutes=DURATION[visit_type])
    specialty = SPECIALTY.get(provider_id)
    valid_patient = re.fullmatch(r"PT-\d{4}", patient_id) is not None
    codes = []
    if specialty is None:
        codes.append("unknown_provider")
    if not valid_patient:
        codes.append("invalid_patient_id")
    allowed = ALLOWED.get(visit_type)
    if specialty is not None and allowed and specialty not in allowed:
        codes.append("visit_type_not_offered")
    if start.minute % 15 or start.second or start.microsecond:
        codes.append("off_slot_grid")
    if start < NOW:
        codes.append("in_past")
    elif start >= NOW + timedelta(days=14):
        codes.append("beyond_horizon")
    if specialty is not None:
        day = start.date()
        blocks = [(datetime.combine(day, a), datetime.combine(day, b)) for a, b in HOURS]
        if day.weekday() >= 5 or not any(a <= start and end <= b for a, b in blocks):
            codes.append("outside_working_hours")
        if any(p == provider_id and s < end and start < e for p, _, s, e in BOOKED):
            codes.append("provider_booked")
    if valid_patient and any(pt == patient_id and s < end and start < e for _, pt, s, e in BOOKED):
        codes.append("patient_conflict")
    return codes


saturday = datetime(2026, 12, 19, 12, 10)
assert check_booking("PRV-04", "bad-id", "procedure", saturday) == [
    "invalid_patient_id",
    "visit_type_not_offered",
    "off_slot_grid",
    "outside_working_hours",
]
tue = datetime(2026, 12, 15)
assert check_booking("PRV-01", "PT-1042", "follow_up", tue.replace(hour=9)) == ["patient_conflict"]
assert check_booking("PRV-01", "PT-2000", "follow_up", tue.replace(hour=10)) == ["provider_booked"]
assert check_booking("PRV-01", "PT-2000", "follow_up", tue.replace(hour=9, minute=30)) == []
assert check_booking("PRV-01", "PT-2000", "follow_up", datetime(2026, 12, 16, 11, 45)) == [
    "outside_working_hours"  # 11:45-12:15 runs into lunch
]
```

**Complexity:** O(A + W) for A booked appointments and W working blocks; O(1) extra space apart
from the result.

**Common mistakes:** returning at the first violation; checking only the start against working
hours (11:45 for 30 minutes runs into lunch); checking the patient only against the same provider;
forgetting that a visit type with no listed specialties is offered by everyone.
## 6. Key facts to remember

| Fact | Value |
|---|---|
| Tests | 88 (44 scheduling, 16 tools, 9 agent, 5 LLM, 14 end-to-end); 97% line coverage locally |
| Tools | 5: `list_providers`, `find_available_slots`, `get_provider_schedule`, `check_booking`, `book_appointment` (only this one needs approval) |
| Booking rules | 10 violation codes in `ViolationCode` |
| Algorithms | half-open intervals, `merge_intervals` O(n log n), `subtract_intervals` O(n + m) after sorting, `align_up`, `free_slots` generator, `earliest_slots` O(limit x log p) |
| Providers | 6 (PRV-01 to PRV-06), 4 specialties; PRV-06 works Mon/Wed/Fri mornings only |
| Visit types | new_patient 45, follow_up 30, procedure 60 (dermatology, cardiology), telehealth 20 minutes |
| Data rows | 35 appointments (2 cancelled), 53 working-hours rows, 4 time-off rows |
| Clinic settings | fixed "now" 2026-12-14 08:00 (Monday), 15-minute grid, 14-day horizon |
| Agent limits | `max_steps` 8; `days` 1-14 (default 7); `limit` 1-20 (default 5) |
| OpenAI adapter | default `gpt-4.1-mini`, 30-second timeout, `max_retries=2` |
| Python versions | 3.11+; CI on 3.11, 3.12, 3.13 |
| Runtime dependencies | 1: `pydantic>=2.7` (`openai>=1.40` optional) |
| Source size | about 1,400 lines in 9 files under `src/scheduling_agent/` |

## 7. Glossary

| Term | Meaning |
|---|---|
| Half-open interval | A range `[start, end)` that includes the start but not the end; touching ranges do not overlap |
| Slot grid | Allowed start times, here every 15 minutes (:00, :15, :30, :45) |
| Booking horizon | How far ahead bookings are allowed; here 14 days after the clinic's "now" |
| Working block | One continuous period of working hours, such as 08:00-12:00; lunch is the gap between blocks |
| Time off | A period a provider is away (conference, admin, vacation); it may span several days |
| K-way merge | Combining k sorted lists into one sorted list by always taking the smallest head |
| Generator | A Python function that uses `yield` to produce values one at a time, only when asked |
| Tool calling | An LLM feature where the model asks the program to run a named function with JSON arguments |
| JSON Schema | A standard JSON description of an object's fields and types, sent to the LLM for each tool |
| Human-in-the-loop | A person must approve an action before the system performs it |
| Outbox | The folder where each approved booking is saved as a JSON audit record |
| Prompt injection | Text that tries to make the model follow new, unwanted instructions |
| Protected health information | Health data about a person that privacy laws protect; this project uses none |
