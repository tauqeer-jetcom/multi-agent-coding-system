"""Sandboxed Python execution runner and CrewAI tool factory."""

from pathlib import Path
import subprocess
import sys
import tempfile
import time

from .schemas import SandboxExecutionResult
from .tracing import TraceRecorder


def execute_python_in_sandbox(
    code: str,
    *,
    timeout_seconds: int = 10,
) -> SandboxExecutionResult:
    """
    Execute self-contained Python code in an isolated temporary directory
    with a hard wall-clock timeout.
    """
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmpdir:
        script_path = Path(tmpdir) / "solution_under_test.py"
        script_path.write_text(code, encoding="utf-8")

        try:
            proc = subprocess.run(
                [sys.executable, str(script_path)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
            duration_ms = int((time.perf_counter() - start) * 1000)
            return SandboxExecutionResult(
                exit_code=proc.returncode,
                stdout=proc.stdout.strip(),
                stderr=proc.stderr.strip(),
                timed_out=False,
                duration_ms=duration_ms,
            )
        except subprocess.TimeoutExpired:
            duration_ms = int((time.perf_counter() - start) * 1000)
            return SandboxExecutionResult(
                exit_code=-1,
                stdout="",
                stderr=f"Execution timed out after {timeout_seconds} seconds.",
                timed_out=True,
                duration_ms=duration_ms,
            )
        except Exception as exc:
            duration_ms = int((time.perf_counter() - start) * 1000)
            return SandboxExecutionResult(
                exit_code=-1,
                stdout="",
                stderr=f"Sandbox runner error: {exc}",
                timed_out=False,
                duration_ms=duration_ms,
            )


def format_execution_result(result: SandboxExecutionResult) -> str:
    """Format execution output deterministically for the Tester agent."""
    return (
        f"EXIT_CODE: {result.exit_code}\n"
        f"DURATION_MS: {result.duration_ms}\n"
        f"STDOUT:\n{result.stdout or '(empty)'}\n"
        f"STDERR:\n{result.stderr or '(empty)'}"
    )


def make_python_runner_tool(
    trace_recorder: TraceRecorder | None = None,
    *,
    timeout_seconds: int = 10,
):
    """Create the CrewAI `run_python_code` tool scoped exclusively to the Tester."""
    from crewai.tools import tool

    @tool("run_python_code")
    def run_python_code(code: str) -> str:
        """
        Execute a self-contained Python script inside an isolated temporary directory
        with a strict timeout. Returns EXIT_CODE, DURATION_MS, STDOUT, and STDERR.
        """
        result = execute_python_in_sandbox(code, timeout_seconds=timeout_seconds)
        if trace_recorder is not None:
            trace_recorder.record_tool_call(
                agent_id="tester_debugger",
                tool_name="run_python_code",
                duration_ms=result.duration_ms,
                exit_code=result.exit_code,
                timed_out=result.timed_out,
            )
        return format_execution_result(result)

    return run_python_code
