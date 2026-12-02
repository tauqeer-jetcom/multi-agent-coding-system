"""CLI entry point for the Multi-Agent Coding System."""

import argparse
from pathlib import Path
import sys

from dotenv import load_dotenv

# Allow running `python main.py` directly without installing the package first
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from multi_agent_coder.crew import run_coding_pipeline


DEFAULT_GOAL = (
    "Write a Python function `merge_intervals(intervals)` that merges overlapping "
    "[start, end] intervals, handling unsorted input, empty lists, and single-point intervals."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the 3-agent CrewAI Coding System.")
    parser.add_argument(
        "--goal",
        type=str,
        default=DEFAULT_GOAL,
        help="Coding task description for the Planner -> Coder -> Tester crew.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional LiteLLM model override (e.g., gpt-4o-mini, gemini/gemini-2.5-flash).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce CrewAI console verbosity.",
    )
    return parser.parse_args()


def main() -> int:
    load_dotenv()
    args = parse_args()
    trace = run_coding_pipeline(
        args.goal,
        model=args.model,
        verbose=not args.quiet,
    )

    print("\n================ PIPELINE TRACE SUMMARY ================")
    print(f"Trace ID   : {trace.trace_id}")
    print(f"Status     : {trace.status}")
    print(f"Model      : {trace.model}")
    print(f"Latency    : {trace.latency_ms} ms")
    print(f"Tool Calls : {len(trace.tool_calls)}")
    print("Trace Log  : traces/pipeline_traces.jsonl")

    if trace.status == "failure":
        print(f"\nError: {trace.error}", file=sys.stderr)
        return 1

    print("\n================ FINAL VERIFIED OUTPUT ================\n")
    print(trace.final_output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
