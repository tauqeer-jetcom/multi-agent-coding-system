"""Unit tests for schemas, sandboxed runner, tracing, and crew least-privilege wiring."""

import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from multi_agent_coder.crew import build_coding_crew
from multi_agent_coder.schemas import TechnicalPlan
from multi_agent_coder.tools import execute_python_in_sandbox, format_execution_result
from multi_agent_coder.tracing import TraceRecorder


class TestSchemas(unittest.TestCase):
    def test_technical_plan_valid(self) -> None:
        plan = TechnicalPlan(
            summary="Merge overlapping intervals.",
            function_signatures=["def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:"],
            edge_cases=["Empty input returns []"],
            test_assertions=["assert merge_intervals([]) == []"],
        )
        self.assertEqual(len(plan.test_assertions), 1)

    def test_technical_plan_rejects_empty_lists(self) -> None:
        with self.assertRaises(ValidationError):
            TechnicalPlan(
                summary="Incomplete plan",
                function_signatures=[],
                edge_cases=["Empty"],
                test_assertions=["assert True"],
            )


class TestSandboxRunner(unittest.TestCase):
    def test_valid_code_succeeds(self) -> None:
        code = "def add(a, b):\n    return a + b\nassert add(2, 3) == 5\nprint('OK')"
        result = execute_python_in_sandbox(code, timeout_seconds=5)
        self.assertEqual(result.exit_code, 0)
        self.assertFalse(result.timed_out)
        self.assertEqual(result.stdout, "OK")
        self.assertEqual(result.stderr, "")

    def test_failing_assertion_returns_nonzero(self) -> None:
        code = "assert 1 == 2, 'math broke'"
        result = execute_python_in_sandbox(code, timeout_seconds=5)
        self.assertNotEqual(result.exit_code, 0)
        self.assertFalse(result.timed_out)
        self.assertIn("AssertionError", result.stderr)

    def test_infinite_loop_trips_timeout(self) -> None:
        code = "while True:\n    pass"
        result = execute_python_in_sandbox(code, timeout_seconds=1)
        self.assertEqual(result.exit_code, -1)
        self.assertTrue(result.timed_out)
        self.assertIn("timed out", result.stderr.lower())

    def test_temp_directory_isolation(self) -> None:
        code = "from pathlib import Path\nPath('artifact.txt').write_text('temp')\nprint('wrote')"
        result = execute_python_in_sandbox(code, timeout_seconds=5)
        self.assertEqual(result.exit_code, 0)
        self.assertFalse(Path("artifact.txt").exists())

    def test_format_execution_result(self) -> None:
        result = execute_python_in_sandbox("print('hi')", timeout_seconds=5)
        formatted = format_execution_result(result)
        self.assertIn("EXIT_CODE: 0", formatted)
        self.assertIn("STDOUT:\nhi", formatted)


class TestTraceRecorder(unittest.TestCase):
    def test_writes_jsonl_trace_with_tool_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            recorder = TraceRecorder(traces_dir=Path(tmpdir))
            recorder.record_tool_call(
                agent_id="tester_debugger",
                tool_name="run_python_code",
                duration_ms=42,
                exit_code=0,
            )
            trace = recorder.finalize(
                user_goal="test goal",
                model="gpt-4o-mini",
                status="success",
                final_output="done",
            )
            log_file = Path(tmpdir) / "pipeline_traces.jsonl"
            self.assertTrue(log_file.exists())
            rows = log_file.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(rows), 1)
            payload = json.loads(rows[0])
            self.assertEqual(payload["trace_id"], trace.trace_id)
            self.assertEqual(len(payload["tool_calls"]), 1)
            self.assertEqual(payload["tool_calls"][0]["tool_name"], "run_python_code")


class TestCrewWiring(unittest.TestCase):
    def test_least_privilege_tool_scoping_and_sequential_process(self) -> None:
        """Verify Planner/Coder have no tools and only Tester gets run_python_code."""
        fake_crewai = types.ModuleType("crewai")
        fake_crewai_tools = types.ModuleType("crewai.tools")

        class FakeAgent:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        class FakeTask:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        class FakeCrew:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        class FakeLLM:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        class FakeProcess:
            sequential = "sequential"

        def fake_tool(name):
            def decorator(fn):
                fn.tool_name = name
                return fn
            return decorator

        fake_crewai.Agent = FakeAgent
        fake_crewai.Task = FakeTask
        fake_crewai.Crew = FakeCrew
        fake_crewai.LLM = FakeLLM
        fake_crewai.Process = FakeProcess
        fake_crewai_tools.tool = fake_tool

        prev_crewai = sys.modules.get("crewai")
        prev_tools = sys.modules.get("crewai.tools")
        sys.modules["crewai"] = fake_crewai
        sys.modules["crewai.tools"] = fake_crewai_tools
        try:
            crew, refs = build_coding_crew(model="gpt-4o-mini", max_tester_iter=5, verbose=False)
            planner, coder, tester = crew.agents
            self.assertEqual(planner.tools, [])
            self.assertEqual(coder.tools, [])
            self.assertEqual(len(tester.tools), 1)
            self.assertEqual(tester.tools[0].tool_name, "run_python_code")
            self.assertEqual(tester.max_iter, 5)
            self.assertEqual(crew.process, "sequential")
            self.assertEqual(refs["plan_task"].output_pydantic, TechnicalPlan)
            self.assertEqual(refs["code_task"].context, [refs["plan_task"]])
            self.assertEqual(refs["test_and_fix_task"].context, [refs["plan_task"], refs["code_task"]])
        finally:
            if prev_crewai is not None:
                sys.modules["crewai"] = prev_crewai
            else:
                sys.modules.pop("crewai", None)
            if prev_tools is not None:
                sys.modules["crewai.tools"] = prev_tools
            else:
                sys.modules.pop("crewai.tools", None)


if __name__ == "__main__":
    unittest.main()
