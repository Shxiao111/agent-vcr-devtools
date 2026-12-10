"""Pydantic v2 contracts shared by proxy, storage, replay, diagnose and eval."""
from __future__ import annotations

import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field

Kind = Literal["llm", "mcp", "alert", "message"]


def new_id(prefix: str = "") -> str:
    return prefix + uuid.uuid4().hex[:12]


class Entry(BaseModel):
    """One recorded step (a CassetteEntry). A Span in the UI is an Entry."""

    id: str = Field(default_factory=lambda: new_id("e_"))
    trace_id: str = ""
    seq: int = 0  # global 1-based step ordinal across LLM + MCP
    kind: Kind = "llm"
    provider: str = ""  # openai | anthropic | mcp | <dataset name>
    endpoint: str = ""  # HTTP path for LLM, JSON-RPC method for MCP
    request: dict[str, Any] = Field(default_factory=dict)
    response: Any = None  # LLM: non-stream-equivalent body; MCP: {"result":..} | {"error":..}
    status: int = 200
    stream: bool = False
    sse: list[str] | None = None  # raw SSE event blocks for faithful stream replay
    tool_name: str | None = None
    is_write: bool = False
    error: str | None = None
    ts: float = Field(default_factory=time.time)
    latency_ms: float = 0.0
    ttft_ms: float | None = None
    usage: dict[str, int] | None = None  # {"input_tokens", "output_tokens"}
    replayed: bool = False  # served from cassette: 0 tokens, 0 side effects
    meta: dict[str, Any] = Field(default_factory=dict)


class Trace(BaseModel):
    id: str = Field(default_factory=lambda: new_id("t_"))
    name: str = ""
    created_at: float = Field(default_factory=time.time)
    parent_id: str | None = None
    fork_step: int | None = None
    fork_mode: str | None = None  # standalone | hybrid
    edits: dict[str, Any] | None = None
    status: str = "recording"
    cassette_path: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


class ForkEdits(BaseModel):
    system_prompt: str | None = None
    tool_output: str | None = None
    model: str | None = None


class ForkResult(BaseModel):
    child_id: str
    parent_id: str
    step: int
    mode: str
    prefix_replayed: int
    live_llm_calls: int
    live_tool_calls: int
    blocked_writes: int
    prefix_live_calls: int = 0  # real upstream calls made for steps < k (must be 0)
    elapsed_ms: float
    output: str = ""


class Finding(BaseModel):
    code: str
    severity: Literal["error", "warning", "info"] = "error"
    step: int
    root_step: int | None = None  # suggested fork point
    message: str
    mast: str = ""  # MAST / AgentDebug taxonomy label
    evidence: dict[str, Any] = Field(default_factory=dict)


class DiagnosisReport(BaseModel):
    trace_id: str
    findings: list[Finding] = Field(default_factory=list)
    root_cause_step: int | None = None
    l2: dict[str, Any] | None = None
    tokens_used: int = 0
    elapsed_ms: float = 0.0
