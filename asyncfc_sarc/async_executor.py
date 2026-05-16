"""
Async Tool Executor — AsyncFC-Style Future-Based Execution.

Implements the AsyncFC execution layer where tool calls return symbolic
futures that can be reasoned over by the LLM before resolution.

Key insight from AsyncFC (arXiv:2605.15077): LLMs can naturally reason
over Future<T> symbols — they don't need the actual result to plan
subsequent steps. This enables:
  - Speculative planning: plan downstream work while tools execute
  - Concurrent execution: fire off multiple tool calls simultaneously
  - Governed execution: wrap futures with governance predicates

This module provides the tool execution layer that GovernedFuture wraps.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Coroutine


# ---------------------------------------------------------------------------
# Tool call and result types
# ---------------------------------------------------------------------------

@dataclass
class ToolCall:
    """A tool invocation request.

    In AsyncFC, the LLM emits tool calls that become symbolic futures.
    The tool call is the 'name' of the future; the result is what
    it resolves to.
    """
    tool_name: str
    params: dict[str, Any] = field(default_factory=dict)
    call_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    caller_id: str = "default"

    # Timing
    submitted_at: float = field(default_factory=time.time)


@dataclass
class ToolResult:
    """The resolved value of a tool call future.

    This is what the symbolic Future<T> resolves to. It includes
    timing data for benchmarking and audit.
    """
    call_id: str
    tool_name: str
    result: Any = None
    error: str | None = None
    success: bool = True

    # Timing
    started_at: float = 0.0
    completed_at: float = 0.0
    duration_ms: float = 0.0


# ---------------------------------------------------------------------------
# Tool registry
# ---------------------------------------------------------------------------

class ToolRegistry:
    """Registry of available tools (async callables)."""

    def __init__(self) -> None:
        self._tools: dict[str, Callable[..., Coroutine]] = {}

    def register(
        self,
        name: str,
        fn: Callable[..., Coroutine] | Callable,
    ) -> None:
        """Register a tool by name. Can be sync or async."""
        self._tools[name] = fn

    def get(self, name: str) -> Callable | None:
        return self._tools.get(name)

    def list_tools(self) -> list[str]:
        return list(self._tools.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._tools


# ---------------------------------------------------------------------------
# Async executor
# ---------------------------------------------------------------------------

class AsyncExecutor:
    """Executes tool calls asynchronously, returning futures.

    This is the AsyncFC execution layer. Tool calls are submitted and
    return asyncio.Future objects that can be awaited later.

    The executor supports:
    - Concurrent execution of multiple tool calls
    - Per-call timeout
    - Error capture (no exceptions escape — errors become ToolResult.error)
    - Timing instrumentation
    """

    def __init__(
        self,
        registry: ToolRegistry | None = None,
        default_timeout: float = 30.0,
    ) -> None:
        self.registry = registry or ToolRegistry()
        self.default_timeout = default_timeout
        self._pending: dict[str, asyncio.Future[ToolResult]] = {}
        self._completed: list[ToolResult] = []
        self._call_count: int = 0

    async def submit(self, call: ToolCall) -> asyncio.Future[ToolResult]:
        """Submit a tool call and return a future that resolves to ToolResult.

        The future represents the symbolic Future<T> from AsyncFC.
        It can be awaited directly or wrapped in a GovernedFuture.
        """
        self._call_count += 1
        loop = asyncio.get_running_loop()
        future: asyncio.Future[ToolResult] = loop.create_future()
        self._pending[call.call_id] = future

        # Start execution in background
        asyncio.create_task(self._execute(call, future))
        return future

    async def submit_many(self, calls: list[ToolCall]) -> list[asyncio.Future[ToolResult]]:
        """Submit multiple tool calls concurrently.

        All calls start executing simultaneously. Returns a list of
        futures in the same order as the input calls.
        """
        futures = []
        for call in calls:
            future = await self.submit(call)
            futures.append(future)
        return futures

    async def _execute(self, call: ToolCall, future: asyncio.Future[ToolResult]) -> None:
        """Execute a single tool call and resolve the future."""
        tool_fn = self.registry.get(call.tool_name)

        if tool_fn is None:
            result = ToolResult(
                call_id=call.call_id,
                tool_name=call.tool_name,
                error=f"Unknown tool: {call.tool_name}",
                success=False,
                started_at=time.time(),
                completed_at=time.time(),
                duration_ms=0.0,
            )
            if not future.done():
                future.set_result(result)
            self._completed.append(result)
            self._pending.pop(call.call_id, None)
            return

        started_at = time.time()
        try:
            # Execute with timeout
            if asyncio.iscoroutinefunction(tool_fn):
                raw_result = await asyncio.wait_for(
                    tool_fn(**call.params),
                    timeout=self.default_timeout,
                )
            else:
                # Sync function — run in executor to avoid blocking
                raw_result = await asyncio.get_running_loop().run_in_executor(
                    None, lambda: tool_fn(**call.params),
                )

            completed_at = time.time()
            result = ToolResult(
                call_id=call.call_id,
                tool_name=call.tool_name,
                result=raw_result,
                success=True,
                started_at=started_at,
                completed_at=completed_at,
                duration_ms=(completed_at - started_at) * 1000,
            )
        except asyncio.TimeoutError:
            completed_at = time.time()
            result = ToolResult(
                call_id=call.call_id,
                tool_name=call.tool_name,
                error=f"Timeout after {self.default_timeout}s",
                success=False,
                started_at=started_at,
                completed_at=completed_at,
                duration_ms=(completed_at - started_at) * 1000,
            )
        except Exception as e:
            completed_at = time.time()
            result = ToolResult(
                call_id=call.call_id,
                tool_name=call.tool_name,
                error=str(e),
                success=False,
                started_at=started_at,
                completed_at=completed_at,
                duration_ms=(completed_at - started_at) * 1000,
            )

        if not future.done():
            future.set_result(result)
        self._completed.append(result)
        self._pending.pop(call.call_id, None)

    async def await_result(self, call_id: str, timeout: float | None = None) -> ToolResult:
        """Await a specific pending future by call ID."""
        future = self._pending.get(call_id)
        if future is None:
            # Already completed — find in completed list
            for result in self._completed:
                if result.call_id == call_id:
                    return result
            raise KeyError(f"No future for call_id={call_id}")

        return await asyncio.wait_for(future, timeout=timeout or self.default_timeout)

    @property
    def stats(self) -> dict[str, Any]:
        return {
            "total_calls": self._call_count,
            "pending": len(self._pending),
            "completed": len(self._completed),
            "tools_registered": len(self.registry.list_tools()),
        }

    def get_completed(self) -> list[ToolResult]:
        return list(self._completed)

    def reset(self) -> None:
        """Reset executor state."""
        self._pending.clear()
        self._completed.clear()
        self._call_count = 0
