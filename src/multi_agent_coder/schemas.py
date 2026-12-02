"""Pydantic contracts for inter-agent handoffs, sandbox execution, and traces."""

from typing import Any, Literal
from pydantic import BaseModel, Field


class TechnicalPlan(BaseModel):
    """Structured blueprint emitted by the Planner and consumed by Coder & Tester."""

    summary: str = Field(..., description="1-2 sentence overview of the implementation.")
    function_signatures: list[str] = Field(
        ..., min_length=1, description="Exact Python function or class signatures."
    )
    edge_cases: list[str] = Field(
        ..., min_length=1, description="Boundary conditions and error cases to handle."
    )
    test_assertions: list[str] = Field(
        ...,
        min_length=1,
        description="Concrete Python assert statements covering normal and edge cases.",
    )


class SandboxExecutionResult(BaseModel):
    """Result returned by the isolated Python subprocess runner."""

    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    duration_ms: int = 0


class ToolAuditEntry(BaseModel):
    """Audit record for a single tool invocation."""

    agent_id: str
    tool_name: str
    timestamp: str
    duration_ms: int
    exit_code: int
    timed_out: bool = False


class PipelineTrace(BaseModel):
    """Observability record persisted per pipeline run."""

    trace_id: str
    user_goal: str
    model: str
    started_at: str
    completed_at: str
    latency_ms: int
    status: Literal["success", "failure"]
    plan_output: Any = None
    code_output: str | None = None
    final_output: str | None = None
    tool_calls: list[ToolAuditEntry] = Field(default_factory=list)
    error: str | None = None
