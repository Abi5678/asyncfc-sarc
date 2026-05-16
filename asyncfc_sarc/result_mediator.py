"""
Result Mediator — Resolves Governance + Execution into Governed Result.

The ResultMediator waits for both the governance predicate future and
the tool execution future, then resolves them into a single GovernedResult.

This is where the three governance modes manifest their different behaviors:

- PRE_EMPTIVE: Wait for governance first; if BLOCK, cancel tool execution
- CONCURRENT: Wait for both; if governance says BLOCK, mark result as blocked
- POST_HOC: Don't wait for governance; audit result after execution

Based on: AsyncFC (arXiv:2605.15077) + SARC (arXiv:2605.07728)
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

from .governance_predicate import GovernanceDecision, GovernanceMode
from .async_executor import ToolResult


# ---------------------------------------------------------------------------
# Governed result
# ---------------------------------------------------------------------------

@dataclass
class GovernedResult:
    """The final result after governance + execution mediation.

    This is the unified type that agents consume. It tells the agent:
    - Was the tool call allowed? (governance_decision)
    - What did the tool return? (tool_result, if executed)
    - Why was it blocked/throttled? (governance_details)
    - How long did governance add? (governance_overhead_ms)
    - What governance mode was used? (governance_mode)
    """
    # Identity
    call_id: str
    tool_name: str

    # Governance
    governance_decision: GovernanceDecision
    governance_mode: GovernanceMode
    governance_details: dict[str, Any] = field(default_factory=dict)
    governance_overhead_ms: float = 0.0

    # Execution
    tool_result: ToolResult | None = None
    executed: bool = False
    blocked: bool = False
    throttled: bool = False

    # Timing
    total_duration_ms: float = 0.0
    resolved_at: float = field(default_factory=time.time)

    @property
    def success(self) -> bool:
        """True if the tool was executed and returned successfully."""
        return self.executed and not self.blocked and (
            self.tool_result is not None and self.tool_result.success
        )

    @property
    def result(self) -> Any:
        """Convenience: the raw tool result, or None if blocked."""
        if self.tool_result is not None:
            return self.tool_result.result
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "tool_name": self.tool_name,
            "governance_decision": self.governance_decision.value,
            "governance_mode": self.governance_mode.value,
            "governance_overhead_ms": round(self.governance_overhead_ms, 3),
            "executed": self.executed,
            "blocked": self.blocked,
            "throttled": self.throttled,
            "success": self.success,
            "total_duration_ms": round(self.total_duration_ms, 3),
        }


# ---------------------------------------------------------------------------
# Result mediator
# ---------------------------------------------------------------------------

class ResultMediator:
    """Resolves governance and execution futures into GovernedResult.

    The mediator implements the three governance resolution strategies:

    PRE_EMPTIVE:
        await governance_future → if BLOCK, cancel tool_future
        else await tool_future → return GovernedResult
        Governance overhead = full governance evaluation time (blocks execution)

    CONCURRENT:
        await asyncio.gather(governance_future, tool_future)
        If governance says BLOCK, mark result as blocked (tool already ran)
        Governance overhead ≈ 0 (ran in parallel)

    POST_HOC:
        await tool_future → return result
        Fire-and-forget governance evaluation for audit trail
        Governance overhead = 0 (non-blocking)
    """

    async def mediate(
        self,
        call_id: str,
        tool_name: str,
        governance_mode: GovernanceMode,
        governance_future: asyncio.Future[tuple[GovernanceDecision, dict[str, Any]]],
        tool_future: asyncio.Future[ToolResult],
        governance_start: float,
    ) -> GovernedResult:
        """Mediate between governance and execution futures.

        Args:
            call_id: Unique call identifier
            tool_name: Tool that was called
            governance_mode: Which resolution strategy to use
            governance_future: Future that resolves to (decision, details)
            tool_future: Future that resolves to ToolResult
            governance_start: When governance evaluation started

        Returns:
            GovernedResult with the mediated outcome
        """
        mediate_start = time.time()

        if governance_mode == GovernanceMode.PRE_EMPTIVE:
            return await self._mediate_pre_emptive(
                call_id, tool_name, governance_future, tool_future, governance_start
            )
        elif governance_mode == GovernanceMode.CONCURRENT:
            return await self._mediate_concurrent(
                call_id, tool_name, governance_future, tool_future, governance_start
            )
        elif governance_mode == GovernanceMode.POST_HOC:
            return await self._mediate_post_hoc(
                call_id, tool_name, governance_future, tool_future, governance_start
            )
        else:
            raise ValueError(f"Unknown governance mode: {governance_mode}")

    async def _mediate_pre_emptive(
        self,
        call_id: str,
        tool_name: str,
        governance_future: asyncio.Future[tuple[GovernanceDecision, dict[str, Any]]],
        tool_future: asyncio.Future[ToolResult],
        governance_start: float,
    ) -> GovernedResult:
        """Pre-emptive: wait for governance, then maybe execute."""
        # Wait for governance first
        governance_decision, governance_details = await governance_future
        governance_done = time.time()
        governance_overhead_ms = (governance_done - governance_start) * 1000

        if governance_decision == GovernanceDecision.BLOCK:
            # Cancel the tool execution
            if not tool_future.done():
                tool_future.cancel()
            return GovernedResult(
                call_id=call_id,
                tool_name=tool_name,
                governance_decision=GovernanceDecision.BLOCK,
                governance_mode=GovernanceMode.PRE_EMPTIVE,
                governance_details=governance_details,
                governance_overhead_ms=governance_overhead_ms,
                blocked=True,
                total_duration_ms=(time.time() - governance_start) * 1000,
            )

        # Governance approved — now await the tool result
        tool_result = await tool_future
        throttled = governance_decision == GovernanceDecision.THROTTLE

        return GovernedResult(
            call_id=call_id,
            tool_name=tool_name,
            governance_decision=governance_decision,
            governance_mode=GovernanceMode.PRE_EMPTIVE,
            governance_details=governance_details,
            governance_overhead_ms=governance_overhead_ms,
            tool_result=tool_result,
            executed=True,
            throttled=throttled,
            total_duration_ms=(time.time() - governance_start) * 1000,
        )

    async def _mediate_concurrent(
        self,
        call_id: str,
        tool_name: str,
        governance_future: asyncio.Future[tuple[GovernanceDecision, dict[str, Any]]],
        tool_future: asyncio.Future[ToolResult],
        governance_start: float,
    ) -> GovernedResult:
        """Concurrent: both governance and execution run in parallel.

        This is the key innovation. Governance verification runs alongside
        tool execution, so the governance overhead is effectively:
            max(governance_time, tool_time) - tool_time
        which is often 0 when governance completes before the tool.
        """
        # Run both concurrently
        gov_result, tool_result = await asyncio.gather(
            governance_future, tool_future,
            return_exceptions=False,
        )

        governance_decision, governance_details = gov_result
        governance_done = time.time()

        # Governance overhead = how much governance added BEYOND tool execution
        tool_duration_ms = tool_result.duration_ms
        total_elapsed_ms = (governance_done - governance_start) * 1000
        governance_overhead_ms = max(0, total_elapsed_ms - tool_duration_ms)

        blocked = governance_decision == GovernanceDecision.BLOCK
        throttled = governance_decision == GovernanceDecision.THROTTLE

        return GovernedResult(
            call_id=call_id,
            tool_name=tool_name,
            governance_decision=governance_decision,
            governance_mode=GovernanceMode.CONCURRENT,
            governance_details=governance_details,
            governance_overhead_ms=governance_overhead_ms,
            tool_result=tool_result,
            executed=True,  # Tool already ran concurrently
            blocked=blocked,
            throttled=throttled,
            total_duration_ms=total_elapsed_ms,
        )

    async def _mediate_post_hoc(
        self,
        call_id: str,
        tool_name: str,
        governance_future: asyncio.Future[tuple[GovernanceDecision, dict[str, Any]]],
        tool_future: asyncio.Future[ToolResult],
        governance_start: float,
    ) -> GovernedResult:
        """Post-hoc: execute immediately, audit afterwards.

        Governance overhead is effectively 0 — we don't wait for it.
        The governance future is started but we don't block on it.
        We await the result and let governance complete in the background.
        """
        # Execute immediately
        tool_result = await tool_future
        execution_done = time.time()

        # Check governance (non-blocking — just await it for audit)
        try:
            governance_decision, governance_details = await asyncio.wait_for(
                governance_future, timeout=5.0
            )
        except asyncio.TimeoutError:
            governance_decision = GovernanceDecision.AUDIT_ONLY
            governance_details = {"note": "governance_check_timed_out"}

        governance_done = time.time()

        # Overhead = time waiting for governance after tool completed
        governance_overhead_ms = max(0, (governance_done - execution_done) * 1000)

        blocked = governance_decision == GovernanceDecision.BLOCK

        return GovernedResult(
            call_id=call_id,
            tool_name=tool_name,
            governance_decision=governance_decision,
            governance_mode=GovernanceMode.POST_HOC,
            governance_details=governance_details,
            governance_overhead_ms=governance_overhead_ms,
            tool_result=tool_result,
            executed=True,  # Always executes
            blocked=False,  # Post-hoc doesn't block (audit only)
            throttled=False,
            total_duration_ms=(execution_done - governance_start) * 1000,
        )

    async def mediate_sync_baseline(
        self,
        call_id: str,
        tool_name: str,
        governance_future: asyncio.Future[tuple[GovernanceDecision, dict[str, Any]]],
        tool_future: asyncio.Future[ToolResult],
        governance_start: float,
    ) -> GovernedResult:
        """Synchronous baseline: governance THEN execution (serial).

        This is the traditional approach where governance blocks before
        execution starts. Used as the benchmark baseline to measure
        the overhead reduction from concurrent governance.
        """
        # Step 1: Await governance (blocking)
        governance_decision, governance_details = await governance_future
        governance_done = time.time()
        governance_overhead_ms = (governance_done - governance_start) * 1000

        if governance_decision == GovernanceDecision.BLOCK:
            if not tool_future.done():
                tool_future.cancel()
            return GovernedResult(
                call_id=call_id,
                tool_name=tool_name,
                governance_decision=GovernanceDecision.BLOCK,
                governance_mode=GovernanceMode.PRE_EMPTIVE,
                governance_details=governance_details,
                governance_overhead_ms=governance_overhead_ms,
                blocked=True,
                total_duration_ms=(time.time() - governance_start) * 1000,
            )

        # Step 2: Execute (blocking)
        tool_result = await tool_future
        throttled = governance_decision == GovernanceDecision.THROTTLE

        return GovernedResult(
            call_id=call_id,
            tool_name=tool_name,
            governance_decision=governance_decision,
            governance_mode=GovernanceMode.PRE_EMPTIVE,
            governance_details=governance_details,
            governance_overhead_ms=governance_overhead_ms,
            tool_result=tool_result,
            executed=True,
            throttled=throttled,
            total_duration_ms=(time.time() - governance_start) * 1000,
        )
