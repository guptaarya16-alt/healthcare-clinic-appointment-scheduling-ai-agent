# Tech Stack - Clinic Appointment Scheduling AI Agent

Author: Arya Gupta

The stack is deliberately small: Python, its standard library and **one runtime dependency**
(Pydantic). The scheduling algorithms, the agent loop and the CLI are plain Python that you can
read end to end; the OpenAI SDK is optional and only needed for `--llm openai`.

## 1. At a glance

| Layer | Technology | Used for | Where in the code |
|---|---|---|---|
| Language | Python 3.11+ | Everything | `src/scheduling_agent/` |
| Standard library | `heapq`, `itertools`, `datetime`, `re`, `csv`, `json`, `argparse`, ... | Algorithms, parsing, files, CLI | all modules (see 2.2) |
| Validation | Pydantic v2 | Data rows, tool arguments, tool JSON schemas | `models.py`, `tools.py`, `agent.py` |
| Agent | Framework-free tool-calling loop | Tool calls, approval gate, step limit, trace | `agent.py` (`Agent`, `Tool`) |
| LLM (optional) | OpenAI Python SDK | Real model via the Chat Completions API | `llm.py` (`OpenAIChat`) |
| LLM (offline) | Rule-based planner | Demo and tests without a key | `planner.py` (`OfflinePlanner`), `llm.py` (`RuleBasedLLM`) |
| Data | CSV + JSON files, in-memory store | Clinic settings, providers, hours, time off, appointments | `data/`, `data.py` (`ScheduleStore`) |
| Packaging | `pyproject.toml`, setuptools, src layout | Install and the `scheduling-agent` command | `pyproject.toml` |
| Testing | pytest, pytest-cov | 88 offline tests, coverage | `tests/` |
| Lint/format | Ruff | Lint rules and formatting | `pyproject.toml` `[tool.ruff]` |
| CI | GitHub Actions | Ruff, tests and CLI smoke test on 3 Python versions | `.github/workflows/ci.yml` |
| License | MIT | Open-source use | `LICENSE` |

## 2. Each technology and why it is used

### 2.1 Python 3.11+

- **What it is:** a general-purpose language and the most common language for AI work.
- **Why this project uses it:** the code needs 3.11 features: `enum.StrEnum` (`Specialty`,
  `VisitType`, `ViolationCode`), `typing.Self` (validators) and `datetime.UTC` (the audit
  timestamp in `tools.py`). `pyproject.toml` sets `requires-python = ">=3.11"`.
- **Where it is used:** every file in `src/scheduling_agent/`.
- **Alternatives considered:** TypeScript or Java; the AI ecosystem is strongest in Python.
- **Trade-offs and limits:** slower than compiled languages; irrelevant at this data size.
- **When I would switch:** if the clinic's platform team only runs JVM or Node services.

### 2.2 Standard-library modules

Every `import` in `src/` was checked. Grouped by job:

| Group | Modules | What they do in THIS project |
|---|---|---|
| Algorithms | `heapq`, `itertools` | `heapq.merge` = k-way merge of provider slot streams; `itertools.islice` stops after `limit` slots (`earliest_slots`) |
| Dates and times | `datetime` | `datetime`, `date`, `time`, `timedelta` for intervals, slot grid and horizon; `dt.UTC` for `booked_at` |
| Text parsing | `re` | Patient id check in `check_booking`; ids, dates, times and keywords in `planner.py` |
| Files and data | `csv`, `json`, `pathlib` | `csv.DictReader` in `read_csv`; JSON for tool results and outbox files; `Path` for folders |
| Data structures | `dataclasses`, `collections`, `collections.abc`, `typing` | Frozen dataclasses (`Interval`, `Tool`, `Step`, `ToolCall`); `defaultdict` for the hours index; `NamedTuple` for `Slot`; `Iterator`, `Callable`, `Protocol`, `Literal`, `TypeVar` |
| Object design | `abc`, `functools`, `enum` | `ABC`/`abstractmethod` for `RuleBasedLLM`; `cached_property` for `hours_by_provider_day`; `StrEnum` |
| CLI and runtime | `argparse`, `logging`, `os`, `sys` | `ask`/`demo` commands and flags; `--verbose`; `OPENAI_API_KEY`/`OPENAI_MODEL`; `sys.stdin.isatty()` decides whether to prompt for approval |
| Typing helper | `__future__` | `from __future__ import annotations` in every module |

- **What it is / why:** Python's built-in modules; the algorithms are short and explainable, so
  they need no heavy library.
- **Where it is used:** see the table.
- **Alternatives considered:** pandas or numpy for the calendars (see section 3).
- **Trade-offs and limits:** I write a few more lines myself, for example interval subtraction.
- **When I would switch:** to optimise many bookings at once (a constraint solver).

### 2.3 Pydantic v2

- **What it is:** a library that validates data against type hints and exports a JSON Schema (a
  standard JSON description of an object's fields).
- **Why this project uses it:** one model validates each CSV row or each tool call from the LLM,
  and generates the JSON schema the LLM sees for that tool.
- **Where it is used:** `models.py` (`Record` with `frozen=True, extra="forbid"`, `ClinicConfig`,
  `Appointment`, `Violation`, ...); `tools.py` (`FindSlotsInput`, `BookingInput`, `BookInput`);
  `agent.py` (`ToolInput`, `model_json_schema`, `to_jsonable_python` from `pydantic_core`).
- **Alternatives considered:** dataclasses plus hand-written checks and schemas - more code that
  can drift out of sync.
- **Trade-offs and limits:** one dependency; errors need shortening for the model (`_describe`).
- **When I would switch:** rarely; it is the standard choice for this job.

### 2.4 Framework-free agent loop

- **What it is:** about 100 lines of logic in `agent.py`: send messages and tool schemas to the
  LLM, run the requested tools, feed results back, stop on a text answer or after `max_steps`.
- **Why this project uses it:** every safety step is visible and tested: unknown tool, invalid
  arguments, approval gate, expected errors, step limit and the `AgentResult.steps` trace.
- **Where it is used:** `agent.py` (`Agent.run`, `Agent._execute`, `Tool.schema`, `deny_all`).
- **Alternatives considered:** LangChain (large abstraction layer for five tools), LangGraph (graph
  workflows with saved state - not needed for one question at a time), CrewAI (multi-agent teams -
  there is one agent), OpenAI Agents SDK (ties the loop to one vendor; this loop also runs the
  offline planner).
- **Trade-offs and limits:** no built-in memory, streaming, parallel tools or persistence.
- **When I would switch:** branching multi-step workflows with saved state, or several agents.

### 2.5 OpenAI Python SDK (optional extra) and OpenAI-compatible endpoints

- **What it is:** the official OpenAI client; the project uses Chat Completions with tool calling.
- **Why this project uses it:** a widely used tool-calling API; `OPENAI_BASE_URL` points the same
  client at any OpenAI-compatible endpoint (for example Azure OpenAI).
- **Where it is used:** `llm.py` (`OpenAIChat`, lazy import so offline mode needs no SDK; model
  `gpt-4.1-mini` or `$OPENAI_MODEL`, 30-second timeout, `max_retries=2`); `cli.py` (`make_llm`
  stops with a clear message if `OPENAI_API_KEY` is missing).
- **Alternatives considered:** other vendor SDKs; each would be one new class implementing the
  `LLM` protocol (`complete(messages, tools)`).
- **Trade-offs and limits:** network, cost, non-deterministic answers; tested only with a fake
  client in `tests/test_llm.py`.
- **When I would switch:** when the organisation requires another provider; only `llm.py` changes.

### 2.6 Offline rule-based planner

- **What it is:** `OfflinePlanner` (`planner.py`), a subclass of `RuleBasedLLM` (`llm.py`). Regular
  expressions find ids, dates, times, specialties and visit types; it then picks a tool or fills an
  answer template from tool output.
- **Why this project uses it:** no key, cost or network, and the same answer every time.
- **Where it is used:** default `--llm offline` in `cli.py`; `tests/test_end_to_end.py`.
- **Alternatives considered:** recorded LLM responses - harder to read and update.
- **Trade-offs and limits:** only fixed patterns (book, check, schedule, find, list).
- **When I would switch:** never remove it; it is the test double. Use a real LLM for free text.

### 2.7 CSV/JSON files and the in-memory store

- **What it is:** `data/clinic.json` plus five CSV files, loaded by `load_store` into
  `ScheduleStore`, a dataclass that indexes providers, visit types and appointments.
- **Why this project uses it:** tiny dataset (6 providers, 35 appointments), easy to read and
  edit; bad rows fail fast with the file name and row number (`read_csv`).
- **Where it is used:** `data.py`; outbox JSON written by `book_appointment` in `tools.py`.
- **Alternatives considered:** SQLite or PostgreSQL.
- **Trade-offs and limits:** bookings are lost when the process ends (the outbox file is the
  durable record); no locking, so two processes could book the same slot.
- **When I would switch:** concurrent users - PostgreSQL with an exclusion constraint on time
  ranges, so the database itself refuses overlaps.

### 2.8 Packaging: pyproject.toml, setuptools, src layout, console script

- **What it is:** `pyproject.toml` declares metadata and dependencies; setuptools builds the
  package from `src/scheduling_agent/`; `[project.scripts]` creates `scheduling-agent`.
- **Why this project uses it:** `pip install -e ".[dev]"` gives a real command, and the src layout
  makes tests import the package the way a user would.
- **Where it is used:** `pyproject.toml` (`[tool.setuptools.packages.find] where = ["src"]`,
  `scheduling-agent = "scheduling_agent.cli:main"`).
- **Alternatives considered:** Poetry, Hatch or uv - fine, but setuptools needs no extra tool.
- **Trade-offs and limits:** no lock file; dependency versions are minimums only.
- **When I would switch:** a team standard such as uv with a lock file.

### 2.9 pytest and pytest-cov

- **What it is:** the most common Python test runner, plus a coverage plugin.
- **Why this project uses it:** fixtures (`sample_store` in `tests/conftest.py` gives each test a
  fresh store), `tmp_path` for outbox files, `parametrize` for one row per violation code.
- **Where it is used:** `tests/` - 88 tests (44 scheduling, 16 tools, 9 agent, 5 LLM,
  14 end-to-end); a local run with `--cov` reported 97% line coverage.
- **Alternatives considered:** `unittest` - more boilerplate.
- **Trade-offs and limits:** coverage shows which lines ran, not that every rule is right.
- **When I would switch:** no reason to.

### 2.10 Ruff

- **What it is:** a fast Python linter and formatter.
- **Why this project uses it:** one tool replaces flake8, isort and black.
- **Where it is used:** `pyproject.toml` (`line-length = 100`, `target-version = "py311"`, rules
  `E, F, W, I, B, UP, SIM, RUF`); CI runs `ruff check .` and `ruff format --check .`.
- **Alternatives considered:** flake8 + isort + black.
- **Trade-offs and limits:** it does not check types (there is no mypy in this project).
- **When I would switch:** I would add a type checker rather than replace Ruff.

### 2.11 GitHub Actions

- **What it is:** CI (continuous integration: run checks on every change) built into GitHub.
- **Why this project uses it:** free and next to the code.
- **Where it is used:** `.github/workflows/ci.yml`: on push to `main` and pull requests,
  `ubuntu-latest`, Python 3.11/3.12/3.13 matrix: install `.[dev]`, Ruff, `pytest --cov`, then
  `scheduling-agent demo` as a smoke test; read-only permissions (`contents: read`).
- **Alternatives considered:** Azure Pipelines, GitLab CI.
- **Trade-offs and limits:** CI runs on Linux only; Windows and macOS are not in the matrix.
- **When I would switch:** when the organisation standardises on another CI system.

### 2.12 MIT license

- **What it is / why:** a short permissive license (`LICENSE`, declared in `pyproject.toml`), so
  anyone can read and reuse the sample.
- **Trade-offs and limits:** no warranty; the data is synthetic and not for clinical use.

## 3. What is deliberately not used, and why

| Not used | Why not here |
|---|---|
| pandas / numpy | Intervals per provider per day are small lists; `sorted`, two pointers and `heapq` are clearer |
| networkx / OR-Tools / scipy | No graph or optimisation problem: one booking is checked at a time |
| A database (SQLite, PostgreSQL) | 35 appointments fit in memory; the first step for real use |
| A web framework (FastAPI, Flask) | A CLI is enough; `scheduling.py` does not depend on the CLI |
| Docker | One `pip install` is enough; there are no services to run |
| LangChain and other agent frameworks | The loop is short and fully tested without them |
| Vector databases and embeddings | No documents to search; all data is structured |
| A timezone library | Naive local times are a stated limitation |

## 4. Dependencies

```toml
[build-system]
requires = ["setuptools>=77"]
build-backend = "setuptools.build_meta"

[project]
requires-python = ">=3.11"
dependencies = ["pydantic>=2.7"]

[project.optional-dependencies]
llm = ["openai>=1.40"]                            # only for --llm openai
dev = ["pytest>=8", "pytest-cov>=5", "ruff>=0.6"]

[project.scripts]
scheduling-agent = "scheduling_agent.cli:main"
```

| Kind | Packages | Installed with |
|---|---|---|
| Runtime | `pydantic>=2.7` | `pip install -e .` |
| Optional | `openai>=1.40` | `pip install -e ".[llm]"` |
| Development | `pytest>=8`, `pytest-cov>=5`, `ruff>=0.6` | `pip install -e ".[dev]"` |

## 5. How the pieces fit together

For `scheduling-agent ask "Book patient PT-1077 with PRV-02 for a follow-up on 2026-12-15 at 10:30"`:

1. `cli.py` - `main` parses the command with `argparse`; `build_agent` calls `load_store` in
   `data.py`, which validates every row with the models in `models.py`.
2. `tools.py` - `build_tools(store, outbox)` creates the five tools as closures over the store.
3. `cli.py` - `make_llm` returns `OfflinePlanner` (or `OpenAIChat`); `make_approver` returns
   auto-approve (`--approve`), an interactive prompt, or `deny_all` when there is no terminal.
4. `agent.py` - `Agent.run` sends the system prompt (with the fixed "now"), the question and the
   tool schemas to the LLM.
5. `planner.py` - the planner requests `check_booking`; `Agent._execute` validates the arguments
   with `BookingInput` and runs the handler, and `scheduling.py` returns no violations.
6. `planner.py` - with a clean check, the planner requests `book_appointment`.
7. `agent.py` - the tool has `requires_approval=True`, so the approver is asked first.
8. `tools.py` - if approved, `book_appointment` re-checks, writes the outbox JSON and adds the
   appointment to the store; if not, the step is `rejected`.
9. `cli.py` - `print_result` prints the question, each step with its status, and the answer.
