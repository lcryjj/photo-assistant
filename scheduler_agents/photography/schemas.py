"""The isolated worker's request/state/result models."""

from typing import Any
from pydantic import BaseModel, Field

# The scheduler imports this module on the worker's main thread. Preload NumPy
# here: importing it for the first time from a worker-pool thread can hang on
# some Windows/OpenBLAS builds when exposure analysis starts.
import numpy  # noqa: F401


class AgentState(BaseModel):
    agent_id: str
    values: dict[str, Any] = Field(default_factory=dict)


class ExecutionRequest(BaseModel):
    request_id: str
    action: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    context: dict[str, Any] = Field(default_factory=dict)
    state: dict[str, Any] = Field(default_factory=dict)


class ExecutionResult(BaseModel):
    request_id: str
    success: bool
    status: str
    message: str = ""
    output: dict[str, Any] = Field(default_factory=dict)
    state_update: dict[str, Any] = Field(default_factory=dict)
    error_code: str | None = None
