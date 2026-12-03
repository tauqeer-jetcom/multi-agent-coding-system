"""
Main module for a LangGraph + Google Gemini code generation & testing loop.
Runs on Windows using sys.executable for subprocess compatibility.
"""

import os
import sys
import subprocess
from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv


# ---------------------------------------------------------------------------
# Load environment variables from .env file
# ---------------------------------------------------------------------------
load_dotenv()
MODEL_NAME = os.getenv("MODEL_NAME", "gemini/Gemini 2.5 Flash")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found in environment variables.")

# Initialize the Google Gemini model
model = ChatGoogleGenerativeAI(
    model=MODEL_NAME,
    google_api_key=GOOGLE_API_KEY,
)


# ---------------------------------------------------------------------------
# State definition using TypedDict
# ---------------------------------------------------------------------------
class AgentState(TypedDict):
    goal: str
    plan: str
    code: str
    test_result: dict
    iterations: int


# ---------------------------------------------------------------------------
# Helper: Extract raw Python code from LLM output (strip ```python fences)
# ---------------------------------------------------------------------------
def extract_code(text: str) -> str:
    """Remove ```python and ``` markers, returning only the raw code."""
    if "```python" in text:
        parts = text.split("```python", 1)[1]
    elif "```" in text:
        parts = text.split("```", 1)[1]
    else:
        parts = text
    return parts.split("```", 1)[0].strip()


# ---------------------------------------------------------------------------
# Node: Planner – creates a plan based on the goal
# ---------------------------------------------------------------------------
def planner(state: AgentState) -> AgentState:
    goal = state["goal"]
    # Ask the model to create a plan
    response = model.invoke(f"Create a step-by-step plan to achieve: {goal}")
    plan = response.content.strip()
    return {"plan": plan, "iterations": state.get("iterations", 0)}


# ---------------------------------------------------------------------------
# Node: Coder – writes Python code based on the plan and extracts raw code
# ---------------------------------------------------------------------------
def coder(state: AgentState) -> AgentState:
    plan = state["plan"]
    # Ask the model to write Python code fulfilling the plan
    response = model.invoke(f"Write a Python script that: {plan}")
    raw_code = extract_code(response.content)
    return {"code": raw_code, "iterations": state.get("iterations", 0) + 1}


# ---------------------------------------------------------------------------
# Node: Tester – runs the generated code safely using sys.executable
# ---------------------------------------------------------------------------
def tester(state: AgentState) -> AgentState:
    code = state["code"]
    # Use sys.executable for 100% Windows compatibility
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        shell=True,
    )
    return {
        "test_result": {
            "returncode": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
        }
    }


# ---------------------------------------------------------------------------
# Conditional edge: decide whether to continue or end
# ---------------------------------------------------------------------------
def should_continue(state: AgentState) -> str:
    """Return END if passed, otherwise return 'coder' to loop."""
    tc = state["test_result"]
    # If code executed successfully OR we've hit max iterations → END
    if tc["returncode"] == 0 or state["iterations"] >= 3:
        return END
    # Otherwise loop back to the coder
    return "coder"


# ---------------------------------------------------------------------------
# Build the LangGraph workflow
# ---------------------------------------------------------------------------
def build_workflow() -> StateGraph:
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("planner", planner)
    workflow.add_node("coder", coder)
    workflow.add_node("tester", tester)

    # Set entry point
    workflow.set_entry_point("planner")

    # Linear edges
    workflow.add_edge("planner", "coder")
    workflow.add_edge("coder", "tester")

    # Conditional edge from tester back to coder or END
    workflow.add_conditional_edges(
        "tester",
        should_continue,
        {
            END: END,
            "coder": "coder",
        },
    )

    return workflow


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def main():
    # Example goal – you can replace this with any desired objective
    goal = "Generate a simple calculator that can add, subtract, multiply, and divide two numbers provided by the user."

    # Initialize workflow
    workflow = build_workflow()

    # Compile the graph
    app = workflow.compile()

    # Run the graph with the initial state
    initial_state: AgentState = {
        "goal": goal,
        "plan": "",
        "code": "",
        "test_result": {},
        "iterations": 0,
    }

    final_state = app.invoke(initial_state)

    # Output results
    print("\n=== FINAL STATE ===")
    print(f"Goal: {final_state.get('goal')}")
    print(f"Plan: {final_state.get('plan')}")
    print(f"Generated Code:\n{final_state.get('code')}")
    print(f"Test Result: {final_state.get('test_result')}")
    print(f"Iterations: {final_state.get('iterations')}")


if __name__ == "__main__":
    main()