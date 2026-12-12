# Business Problem - Clinic Appointment Scheduling AI Agent

Author: Arya Gupta

> Note: synthetic-data portfolio project; it describes a general industry problem, not a specific company.

## 1. The problem in one paragraph

At a multi-specialty outpatient clinic, the front desk answers two questions all day: "When is the
earliest appointment?" and "Can this patient come at this time?". The honest answer depends on many
rules at once: working hours and lunch breaks, part-time days, existing appointments,
cancellations, conferences and vacations, the length of the visit type, which specialties offer
it, how far ahead bookings are allowed, and whether the patient already has another appointment.
When a person checks these rules by eye, it is easy to miss one. The result is a double-booking, a
wasted slot or a patient who hears "no" without a clear reason. This project, set in the fictional
**Lakeside Family Clinic** (six providers, four specialties), shows how a small AI agent can find
free slots, explain **every** reason a time is not bookable, and book **only after a human
approves**.

## 2. Who is affected

| Role | What they need | Pain today |
|---|---|---|
| Front-desk staff | A fast, correct answer while the patient waits | Several calendars and rules to check by hand; one missed rule means a call back later |
| Providers (doctors) | A day without double-bookings, overruns into lunch or visits they do not offer | Conflicts in their calendar that someone has to fix on the day |
| Clinic managers | Full use of provider time and a record of who booked what | Free slots stay hidden (for example after a cancellation); bookings are hard to audit |
| Patients (indirectly) | The earliest suitable time, and a clear reason if their time does not work | Long calls and repeated "let me check" moments |

## 3. How the work is done today

A typical manual process without decision support:

1. The patient asks for a visit ("a dermatology follow-up, as soon as possible").
2. Staff work out the visit length and which specialty or provider can do it.
3. They open each matching provider's calendar, day by day, looking for a gap.
4. They check the gap is long enough, inside working hours, not across lunch and not during time
   off such as a conference.
5. They check the patient has no other appointment at that time, with any provider.
6. They book the slot and, if something was missed, fix it later by phone.

Why this is slow, inconsistent or risky:

- **Slow.** Comparing calendars across providers and days is repetitive and grows with each one.
- **Inconsistent.** Two staff members can give different answers, depending on which rule each
  one remembered.
- **Risky.** A missed rule leads to a double-booking, a visit type the provider does not offer, or
  a visit that runs into lunch.
- **One reason at a time.** People stop at the first problem; the next one is found on the second
  try.
- **Hidden capacity.** A cancelled appointment frees time only if someone notices it.

## 4. Why it matters

The impact is described qualitatively; this project does not measure it.

- **Money.** Unused provider time is lost capacity; an unnoticed cancelled slot is a lost visit.
- **Risk.** Double-bookings and wrong visit types cause rework, longer waits and frustration.
- **Patient experience.** Patients want the earliest suitable time and a clear explanation.
- **Compliance.** Real schedules contain protected health information (health data that privacy
  laws protect), so a real system needs access control and an audit trail.
- **Staff time.** Time spent hunting for gaps is time not spent helping the patient at the desk.

## 5. What this project does

| Pain point | How the agent helps | Where in the code |
|---|---|---|
| Finding gaps by hand | Free time = working blocks minus booked appointments and time off | `src/scheduling_agent/scheduling.py`: `merge_intervals`, `subtract_intervals`, `free_intervals` |
| Slots that cross lunch or start at odd times | Only 15-minute grid starts where the whole visit fits | `scheduling.py`: `align_up`, `free_slots` |
| "Earliest slot across several providers" | Lazy k-way merge of each provider's time-sorted slots | `scheduling.py`: `earliest_slots`; tool `find_available_slots` in `tools.py` |
| Problems found one at a time | Every violated rule is returned at once (ten rule codes) | `scheduling.py`: `check_booking`; tool `check_booking` in `tools.py` |
| Cancelled time stays hidden | Cancelled appointments never block time | `data.py`: `ScheduleStore.active_appointments` |
| Patient double-booking | Checks the patient's booked appointments with any provider | `scheduling.py`: `_patient_violations` |
| Seeing a provider's day | Working hours, bookings, time off and free time on one day | tool `get_provider_schedule` in `tools.py` |
| Unattended or stale bookings | Booking only after human approval, with a re-check at that moment | tool `book_appointment` in `tools.py`; `Agent._execute` in `agent.py` |
| No audit trail | Each approved booking writes a JSON record to the outbox folder | `tools.py`: `book_appointment` |
| Plain-English questions | Tool-calling agent turns a question into tool calls and an answer | `agent.py`: `Agent.run`; `planner.py`: `OfflinePlanner`; `llm.py`: `OpenAIChat` |

## 6. A day in the life

It is Monday morning; the clinic's fixed "now" in the sample data is 2026-12-14 08:00. Sam, a
front-desk staff member, has the agent open in a terminal. A caller wants a dermatology follow-up
as soon as possible. Sam asks "Find the earliest follow-up appointment with dermatology.":

```text
Earliest follow_up slots (30 min) for dermatology, 2026-12-14 to 2026-12-20:
  1. Monday 2026-12-14 14:00-14:30 - Dr. Priya Raman (PRV-02)
  2. Tuesday 2026-12-15 09:30-10:00 - Dr. Priya Raman (PRV-02)
Providers searched: PRV-02, PRV-03.
```

Sam did not know that Dr. Raman's Monday morning is full, that 14:00 is free only because
appointment APT-5008 was cancelled, or that the other dermatologist (PRV-03) is at a conference
until Thursday. Next, a nurse asks whether patient PT-1042 can see PRV-01 on Tuesday at 09:00:

```text
PT-1042 with PRV-01, follow_up on 2026-12-15 09:00-09:30: NOT bookable (1 reason(s)):
  - [patient_conflict] PT-1042 already has an overlapping appointment: APT-5015 with PRV-05 on 2026-12-15 08:45-09:15.
```

Finally, Sam asks to book PT-1077 with PRV-02 on Tuesday at 10:30. The agent checks first
(10:30-11:00 ends exactly when the next appointment starts), then asks for approval. In the demo
nobody approves, so nothing is booked:

```text
PT-1077 with PRV-02, follow_up on 2026-12-15 10:30-11:00: bookable - no conflicts found.
Booking was NOT done: it needs human approval.
```

With approval, the agent books APT-5036 and writes `booking-APT-5036.json` to the outbox folder.

## 7. Why an AI agent

| Responsibility | Done by | Why |
|---|---|---|
| Free time, slots, earliest search, booking rules | Plain Python in `scheduling.py` | Must be correct and give the same answer every time |
| Input validation | Pydantic models in `models.py` and `tools.py` | Bad ids, dates or unknown fields are rejected before a tool runs |
| Understanding the question, choosing tools | The LLM (or the offline planner) | Staff ask in plain English, in many different ways |
| Writing the short answer | The LLM (or planner templates) | Built from tool results, not invented |
| Saying yes to a booking | A human | A booking is a real-world action and needs accountability |

- **Why not only a script?** A script needs exact commands and arguments; the agent accepts a
  normal sentence, picks the tool and fills in the arguments.
- **Why not only a dashboard?** A dashboard shows calendars, but a person must still compare them
  and apply every rule. The agent does that and explains each violated rule in words.
- **Why human approval?** `book_appointment` is the only tool that changes anything. It runs only
  after a person says yes and re-checks every rule at that moment.

## 8. How success would be measured

KPIs (key performance indicators) a real deployment would track. **None of them are measured in
this project**, which runs on synthetic data only.

- Average time from a patient's request to a confirmed slot.
- Double-bookings or same-day schedule fixes per week.
- Share of provider working time that is booked, and share of cancelled slots that are re-booked.
- How often staff need a second or third try before a booking works.
- Share of agent suggestions that staff approve, and the reasons for rejections.
- Agreement between the agent's booking check and a manual review on a sample of requests.

## 9. Scope, assumptions and limitations

**Implemented:** free-time calculation, 15-minute slot grid, earliest-slot search across
providers, ten booking rules, five tools, offline and OpenAI modes, human approval with a re-check,
JSON audit file, step trace and 88 automated tests.

**Assumptions**

- All data is synthetic: invented provider names and opaque patient ids (`PT-####`).
- The clinic's "now" is fixed at 2026-12-14 08:00 (`data/clinic.json`) instead of the real clock.
- Fixed visit lengths (new patient 45, follow-up 30, procedure 60, telehealth 20 minutes); bookings
  up to 14 days ahead.

**Limitations**

- Naive local datetimes: no time zones and no daylight-saving changes.
- Appointments live in memory; a booking is not written back to the CSV file, and the outbox JSON
  is the only durable record. Two processes could book the same slot.
- No rooms, equipment, buffers between visits, waitlists, reminders, or cancel/reschedule.
- Busy time is found by scanning all appointments; the offline planner knows fixed question patterns.
- Not a tool for real clinical scheduling or patient decisions.

## 10. Next steps for the business

Ideas only - **not implemented**:

- Connect to a real scheduling system through its API, with access control and audit logging.
- Store appointments in a database that itself prevents overlapping bookings.
- Add cancel and reschedule tools behind the same approval gate.
- Rank slots by patient preferences (morning or afternoon, preferred provider).
- Support clinic time zones and daylight-saving changes.
- Run a pilot alongside the current process and track the KPIs in section 8.
