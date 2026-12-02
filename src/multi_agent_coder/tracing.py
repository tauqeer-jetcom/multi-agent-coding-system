"""Structured trace and tool-audit logging for the multi-agent pipeline."""

from datetime import datetime, timezone
from pathlib import Path
import time
import uuid

from .schemas import PipelineTrace, ToolAuditEntry


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TraceRecorder:
    """Captures shared trace_id, tool audit events, and final pipeline telemetry."""

    def __init__(self, traces_dir: Path | None = None) -> None:
        self.trace_id: str = str(uuid.uuid4())
        self.started_at: str = _utc_now_iso()
        self._start_perf: float = time.perf_counter()
        self.tool_calls: list[ToolAuditEntry] = []
        self.traces_dir: Path = traces_dir or Path("traces")

    def record_tool_call(
        self,
        *,
        agent_id: str,
        tool_name: str,
        duration_ms: int,
        exit_code: int,
        timed_out: bool = False,
    ) -> None:
        """Append an audit log entry for a tool execution."""
        self.tool_calls.append(
            ToolAuditEntry(
                agent_id=agent_id,
                tool_name=tool_name,
                timestamp=_utc_now_iso(),
                duration_ms=duration_ms,
                exit_code=exit_code,
                timed_out=timed_out,
            )
        )

    def finalize(
        self,
        *,
        user_goal: str,
        model: str,
        status: str,
        plan_output: object = None,
        code_output: str | None = None,
        final_output: str | None = None,
        error: str | None = None,
    ) -> PipelineTrace:
        """Build the PipelineTrace and append it to pipeline_traces.jsonl."""
        latency_ms = int((time.perf_counter() - self._start_perf) * 1000)
        trace = PipelineTrace(
            trace_id=self.trace_id,
            user_goal=user_goal,
            model=model,
            started_at=self.started_at,
            completed_at=_utc_now_iso(),
            latency_ms=latency_ms,
            status=status,
            plan_output=plan_output,
            code_output=code_output,
            final_output=final_output,
            tool_calls=self.tool_calls,
            error=error,
        )

        self.traces_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.traces_dir / "pipeline_traces.jsonl"
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(trace.model_dump_json() + "\n")

        return trace
