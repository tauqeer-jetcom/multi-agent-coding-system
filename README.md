# Multi-Agent Coding System (CrewAI)

A 3-agent sequential coding pipeline built with **CrewAI**, explicit Pydantic inter-agent contracts, least-privilege tool scoping, sandboxed Python execution, and JSONL observability traces.

## Architecture

```text
User Goal ─▶ [1. Planner] ─(TechnicalPlan)─▶ [2. Coder] ─(Draft Code)─▶ [3. Tester/Debugger]
               (No tools)                     (No tools)                  (run_python_code)
                                                                               │
                                                                   [max_iter=5 circuit breaker]
                                                                               ▼
                                                                   Final Code + Trace JSONL
```

| Agent | Responsibility | Permitted Tools | Failure Guard |
|---|---|---|---|
| **Planner** | Decomposes goal into `TechnicalPlan` (signatures, edge cases, `assert` cases) | `[]` (None) | Strict Pydantic schema |
| **Coder** | Implements self-contained Python code matching the blueprint | `[]` (None) | No stubs/TODOs instruction |
| **Tester/Debugger** | Executes code + tests in an isolated temp dir, fixes bugs, verifies `EXIT_CODE: 0` | `run_python_code` | `max_iter=5` & `10s` timeout |

## Setup

> **Note on Python versions:** CrewAI wheels typically target **Python 3.10–3.13**. If you are on Python 3.14 and `pip install crewai` fails to build a dependency wheel, create a Python 3.12 virtual environment (`uv venv --python 3.12` or `conda create -n crew python=3.12`).

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure your API key & model
Copy-Item .env.example .env
# Edit .env with your OPENAI_API_KEY (or GEMINI_API_KEY / GROQ_API_KEY + MODEL_NAME)
```

## Run the Pipeline

```powershell
python main.py
```

Or pass a custom coding goal and model:

```powershell
python main.py --goal "Write a Python function to validate IPv4 addresses." --model gemini/gemini-2.5-flash
```

Every run writes a structured audit trace (including `trace_id`, latency, and Tester tool calls) to `traces/pipeline_traces.jsonl`.

## Tests & Evals

Run deterministic unit tests (verifies Pydantic contracts, sandbox isolation, timeout enforcement, trace logging, and least-privilege crew wiring without requiring an API key):

```powershell
python -m unittest discover -s tests -v
```

Run the starter eval suite:

```powershell
# Validate eval suite structure offline
python evals/run_evals.py

# Run live end-to-end evals against your configured LLM
python evals/run_evals.py --live
```
