"""Starter evaluation harness for the Multi-Agent Coding System."""

import argparse
import json
from pathlib import Path
import re
import sys

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from multi_agent_coder.crew import run_coding_pipeline
from multi_agent_coder.tools import execute_python_in_sandbox


def extract_python_code(raw_output: str) -> str:
    """Extract the first Python fenced block, or fall back to raw text."""
    match = re.search(r"```(?:python)?\s*(.*?)```", raw_output, flags=re.DOTALL)
    return match.group(1).strip() if match else raw_output.strip()


def run_evals(*, live: bool, model: str | None) -> int:
    cases_path = Path(__file__).resolve().parent / "cases.json"
    cases = json.loads(cases_path.read_text(encoding="utf-8"))

    if not live:
        print(f"Dry-run validated {len(cases)} eval cases in {cases_path}.")
        print("Pass `--live` with an API key configured in .env to run full pipeline evals.")
        return 0

    passed_count = 0
    for case in cases:
        print(f"\n[EVAL] Running case: {case['id']} ...")
        trace = run_coding_pipeline(case["goal"], model=model, verbose=False)
        if trace.status != "success" or not trace.final_output:
            print(f"  FAIL (pipeline error): {trace.error}")
            continue

        candidate_code = extract_python_code(trace.final_output)
        harness = candidate_code + "\n\n" + "\n".join(case["assertions"])
        exec_result = execute_python_in_sandbox(harness, timeout_seconds=10)

        if exec_result.exit_code == 0:
            passed_count += 1
            print(f"  PASS (trace_id={trace.trace_id}, latency={trace.latency_ms}ms)")
        else:
            print(f"  FAIL (trace_id={trace.trace_id}):\n{exec_result.stderr}")

    print(f"\nEval Score: {passed_count}/{len(cases)} passed")
    return 0 if passed_count == len(cases) else 1


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Evaluate the Multi-Agent Coding System.")
    parser.add_argument("--live", action="store_true", help="Execute live LLM calls.")
    parser.add_argument("--model", type=str, default=None, help="Optional model override.")
    args = parser.parse_args()
    return run_evals(live=args.live, model=args.model)


if __name__ == "__main__":
    raise SystemExit(main())
