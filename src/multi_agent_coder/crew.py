"""CrewAI 3-agent sequential coding pipeline (Planner -> Coder -> Tester/Debugger)."""

import os
from pathlib import Path
from typing import Any

from .schemas import PipelineTrace, TechnicalPlan
from .tools import make_python_runner_tool
from .tracing import TraceRecorder


def build_coding_crew(
    *,
    model: str | None = None,
    trace_recorder: TraceRecorder | None = None,
    max_tester_iter: int | None = None,
    timeout_seconds: int | None = None,
    verbose: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """
    Construct the 3-agent CrewAI pipeline with strict least-privilege scoping
    and bounded retry loop on the Tester/Debugger.
    """
    from crewai import Agent, Crew, LLM, Process, Task

    resolved_model = model or os.getenv("MODEL_NAME", "gpt-4o-mini")
    resolved_max_iter = max_tester_iter or int(os.getenv("MAX_TESTER_ITERATIONS", "5"))
    resolved_timeout = timeout_seconds or int(os.getenv("SANDBOX_TIMEOUT_SECONDS", "10"))

    llm = LLM(model="gemini/gemini-3.5-flash-lite", temperature=0.1)
    run_python_code = make_python_runner_tool(
        trace_recorder=trace_recorder,
        timeout_seconds=resolved_timeout,
    )

    planner = Agent(
        role="Principal Software Architect",
        goal=(
            "Break down the user's coding goal into an unambiguous technical blueprint, "
            "exact function signatures, edge cases, and runnable Python assertions."
        ),
        backstory=(
            "You design clear, deterministic Python blueprints. You specify exact function "
            "names, parameter types, edge cases, and concrete test assertions. "
            "You NEVER write the full implementation code."
        ),
        tools=[],  # Least privilege: Planner cannot execute code
        llm=llm,
        verbose=verbose,
        allow_delegation=False,
    )

    coder = Agent(
        role="Senior Python Developer",
        goal="Write clean, self-contained Python code strictly matching the Planner's blueprint.",
        backstory=(
            "You translate architectural blueprints into PEP-8 compliant, runnable Python code. "
            "You implement every edge case and never leave TODOs or placeholder stubs."
        ),
        tools=[],  # Least privilege: Coder writes code only
        llm=llm,
        verbose=verbose,
        allow_delegation=False,
    )

    tester = Agent(
        role="Staff QA & Debugging Engineer",
        goal=(
            "Execute the Coder's code against all planned and edge-case assert tests, "
            "fix any logic or runtime bugs directly in the code, and confirm EXIT_CODE: 0."
        ),
        backstory=(
            "You NEVER trust code by reading it—you ALWAYS execute it via `run_python_code`. "
            "If any test fails or raises an exception, you are forbidden from merely listing "
            "complaints: you must edit the code directly, re-run `run_python_code`, and repeat "
            "until EXIT_CODE: 0. If you hit your iteration cap without passing, halt and return "
            "the latest code along with the exact traceback."
        ),
        tools=[run_python_code],  # Least privilege: ONLY Tester gets code execution
        llm=llm,
        max_iter=resolved_max_iter,  # Circuit breaker against infinite fix loops
        verbose=verbose,
        allow_delegation=False,
    )

    plan_task = Task(
        description=(
            "Analyze the following goal and produce a structured TechnicalPlan:\n"
            "USER GOAL: {user_goal}\n\n"
            "Define exact function signatures, edge cases, and valid Python `assert` statements."
        ),
        expected_output="A structured TechnicalPlan JSON matching the required schema.",
        output_pydantic=TechnicalPlan,
        agent=planner,
    )

    code_task = Task(
        description=(
            "Implement the Python solution for:\n"
            "USER GOAL: {user_goal}\n\n"
            "Strictly follow the Planner's TechnicalPlan signatures and edge cases. "
            "Output ONLY self-contained Python code with no missing imports or stubs."
        ),
        expected_output="Complete, runnable Python code implementing the TechnicalPlan.",
        context=[plan_task],
        agent=coder,
    )

    test_and_fix_task = Task(
        description=(
            "1. Take the Coder's Python code and the Planner's TechnicalPlan.\n"
            "2. Build a runnable test script containing the solution code plus an "
            "`if __name__ == '__main__':` block executing all `test_assertions` and any "
            "extra boundary tests for the listed `edge_cases`.\n"
            "3. Run the script using `run_python_code`.\n"
            "4. If EXIT_CODE != 0, fix the bug directly in the solution code and re-run "
            "`run_python_code` until EXIT_CODE == 0.\n"
            "5. Return the final verified Python code (without test clutter unless in "
            "`if __name__ == '__main__':`), followed by the observed execution output."
        ),
        expected_output=(
            "The final working Python code verified by `run_python_code` (EXIT_CODE: 0) "
            "and a short summary of tests executed and bugs fixed."
        ),
        context=[plan_task, code_task],
        agent=tester,
    )

    crew = Crew(
        agents=[planner, coder, tester],
        tasks=[plan_task, code_task, test_and_fix_task],
        process=Process.sequential,
        verbose=verbose,
    )

    task_refs = {
        "plan_task": plan_task,
        "code_task": code_task,
        "test_and_fix_task": test_and_fix_task,
        "model": resolved_model,
    }
    return crew, task_refs


def _extract_task_output(task: Any) -> Any:
    output = getattr(task, "output", None)
    if output is None:
        return None
    if getattr(output, "pydantic", None) is not None:
        return output.pydantic.model_dump()
    return getattr(output, "raw", str(output))


def run_coding_pipeline(
    user_goal: str,
    *,
    model: str | None = None,
    traces_dir: Path | None = None,
    verbose: bool = True,
) -> PipelineTrace:
    """Execute the 3-agent CrewAI pipeline and always emit a structured PipelineTrace."""
    recorder = TraceRecorder(traces_dir=traces_dir)
    resolved_model = model or os.getenv("MODEL_NAME", "gpt-4o-mini")

    try:
        crew, task_refs = build_coding_crew(
            model=resolved_model,
            trace_recorder=recorder,
            verbose=verbose,
        )
        result = crew.kickoff(inputs={"user_goal": user_goal})
        return recorder.finalize(
            user_goal=user_goal,
            model=task_refs["model"],
            status="success",
            plan_output=_extract_task_output(task_refs["plan_task"]),
            code_output=_extract_task_output(task_refs["code_task"]),
            final_output=getattr(result, "raw", str(result)),
        )
    except Exception as exc:
        return recorder.finalize(
            user_goal=user_goal,
            model=resolved_model,
            status="failure",
            error=str(exc),
        )
