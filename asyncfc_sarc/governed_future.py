"""
GovernedFuture and GovernedFutureOrchestrator — Core Orchestrator.

This is the central module of the AsyncFC-SARC synthesis. It combines:

- AsyncFC's future-based async execution (symbolic Future<T>)
- SARC's governance enforcement (constraint evaluation at structural points)
- Risk-stratified governance modes (pre-emptive, concurrent, post-hoc)

The GovernedFuture wraps a tool execution future with a governance
predicate future, and the orchestrator manages their lifecycle.

Key innovation:
  Traditional: agent → governance(blocking) → tool(blocking) → result
  Governed:    agent → future[governance(concurrent)] + future[tool(concurrent)] → governed_result

Based on: AsyncFC (arXiv:2605.15077) + SARC (arXiv:2605.07728)
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from .governance_predicate import (
    GovernanceDecision,
    GovernanceMode,
    GovernancePredicate,
    RiskLevel,
    RiskProfile,
)
from .async_executor import AsyncExecutor, ToolCall, ToolResult
from .result_mediator import GovernedResult, ResultMediator
from .audit_trail import AuditEntry, AuditTrail


# ---------------------------------------------------------------------------
# GovernedFuture — a future with governance
# ---------------------------------------------------------------------------

class GovernedFuture:
    """A tool execution future wrapped with governance verification.

    The GovernedFuture represents a pending tool call whose resolution
    depends on both:
      1. The tool execution completing (AsyncFC future)
      2. The governance predicate resolving (SARC constraint evaluation)

    The governance mode determines *how* these two futures interact:
      - PRE_EMPTIVE: governance must resolve before tool executes
      - CONCURRENT: both run in parallel
      - POST_HOC: tool executes, governance audits after

    Usage:
        future = await orchestrator.submit("delete_user", {"user_id": 123})
        result = await future  # Resolves to GovernedResult
    """

    def __init__(
        self,
        call_id: str,
        tool_name: str,
        governance_mode: GovernanceMode,
        governance_predicate: GovernancePredicate,
        executor: AsyncExecutor,
        mediator: ResultMediator,
        audit_trail: AuditTrail,
        tool_params: dict[str, Any],
        context: dict[str, Any] | None = None,
        agent_id: str = "default",
    ) -> None:
        self.call_id = call_id
        self.tool_name = tool_name
        self.governance_mode = governance_mode
        self._predicate = governance_predicate
        self._executor = executor
        self._mediator = mediator
        self._audit_trail = audit_trail
        self._tool_params = tool_params
        self._context = context or {}
        self._agent_id = agent_id

        # Futures (set when started)
        self._governance_future: asyncio.Future | None = None
        self._tool_future: asyncio.Future[ToolResult] | None = None
        self._result: GovernedResult | None = None

        # Timing
        self._submitted_at = time.time()
        self._governance_started_at: float = 0.0
        self._started: bool = False

    async def start(self) -> None:
        """Start governance evaluation and tool execution.

        This creates both futures according to the governance mode:
          - PRE_EMPTIVE: only governance future starts; tool starts after approval
          - CONCURRENT: both futures start simultaneously
          - POST_HOC: only tool future starts; governance starts after
        """
        if self._started:
            return
        self._started = True
        self._governance_started_at = time.time()

        loop = asyncio.get_running_loop()

        if self.governance_mode == GovernanceMode.PRE_EMPTIVE:
            # Start governance first; tool starts only if approved
            self._governance_future = loop.create_future()
            asyncio.create_task(self._run_governance())
            # Tool future is NOT started yet — will be started by _resolve
            self._tool_future = None

        elif self.governance_mode == GovernanceMode.CONCURRENT:
            # Start both simultaneously
            self._governance_future = loop.create_future()
            asyncio.create_task(self._run_governance())
            call = ToolCall(
                tool_name=self.tool_name,
                params=self._tool_params,
                call_id=self.call_id,
                caller_id=self._agent_id,
            )
            self._tool_future = await self._executor.submit(call)

        elif self.governance_mode == GovernanceMode.POST_HOC:
            # Start tool immediately; governance starts after
            call = ToolCall(
                tool_name=self.tool_name,
                params=self._tool_params,
                call_id=self.call_id,
                caller_id=self._agent_id,
            )
            self._tool_future = await self._executor.submit(call)
            # Governance will be started lazily by the mediator
            self._governance_future = loop.create_future()
            asyncio.create_task(self._run_governance())

    async def _run_governance(self) -> None:
        """Run the governance predicate evaluation."""
        try:
            decision, details = await self._predicate.evaluate(
                self.tool_name, self._tool_params, self._context,
            )
            if not self._governance_future.done():
                self._governance_future.set_result((decision, details))
        except Exception as e:
            if not self._governance_future.done():
                self._governance_future.set_result((
                    GovernanceDecision.BLOCK,
                    {"error": str(e), "fallback": "block_on_error"},
                ))

    async def _start_tool_if_needed(self) -> None:
        """Start tool execution (used in pre-emptive mode after governance approves)."""
        if self._tool_future is not None:
            return
        call = ToolCall(
            tool_name=self.tool_name,
            params=self._tool_params,
            call_id=self.call_id,
            caller_id=self._agent_id,
        )
        self._tool_future = await self._executor.submit(call)

    def __await__(self):
        """Await the governed future to get the GovernedResult."""
        return self._resolve().__await__()

    async def _resolve(self) -> GovernedResult:
        """Resolve the governed future into a GovernedResult."""
        if self._result is not None:
            return self._result

        await self.start()

        if self.governance_mode == GovernanceMode.PRE_EMPTIVE:
            # For pre-emptive: mediator handles starting the tool after governance
            # We need to create the tool future for the mediator
            # First check governance
            gov_decision, gov_details = await self._governance_future
            if gov_decision != GovernanceDecision.BLOCK:
                await self._start_tool_if_needed()

            if self._tool_future is None:
                # Blocked — create a dummy future for the mediator
                loop = asyncio.get_running_loop()
                self._tool_future = loop.create_future()
                self._tool_future.set_result(ToolResult(
                    call_id=self.call_id,
                    tool_name=self.tool_name,
                    success=False,
                    error="blocked_by_governance",
                ))

            self._result = await self._mediator.mediate(
                call_id=self.call_id,
                tool_name=self.tool_name,
                governance_mode=self.governance_mode,
                governance_future=self._governance_future,
                tool_future=self._tool_future,
                governance_start=self._governance_started_at,
            )
        else:
            self._result = await self._mediator.mediate(
                call_id=self.call_id,
                tool_name=self.tool_name,
                governance_mode=self.governance_mode,
                governance_future=self._governance_future,
                tool_future=self._tool_future,
                governance_start=self._governance_started_at,
            )

        # Record in audit trail
        self._record_audit(self._result)
        return self._result

    def _record_audit(self, result: GovernedResult) -> None:
        """Record the governance decision in the audit trail."""
        entry = AuditEntry(
            call_id=self.call_id,
            tool_name=self.tool_name,
            governance_mode=result.governance_mode,
            governance_decision=result.governance_decision,
            risk_level=self._predicate.get_risk_level(self.tool_name),
            governance_details=result.governance_details,
            governance_overhead_ms=result.governance_overhead_ms,
            executed=result.executed,
            blocked=result.blocked,
            throttled=result.throttled,
            tool_success=result.tool_result.success if result.tool_result else False,
            tool_duration_ms=result.tool_result.duration_ms if result.tool_result else 0.0,
            submitted_at=self._submitted_at,
            governance_started_at=self._governance_started_at,
            resolved_at=result.resolved_at,
            agent_id=self._agent_id,
        )
        self._audit_trail.record(entry)


# ---------------------------------------------------------------------------
# GovernedFutureOrchestrator — the main entry point
# ---------------------------------------------------------------------------

class GovernedFutureOrchestrator:
    """Orchestrates governed async tool execution.

    This is the main entry point for the AsyncFC-SARC system. It manages:
      - Tool registration (via AsyncExecutor)
      - Risk profile registration (via GovernancePredicate)
      - Future creation and lifecycle
      - Audit trail management

    Usage:
        orchestrator = GovernedFutureOrchestrator()

        # Register tools
        orchestrator.register_tool("get_user", fetch_user)
        orchestrator.register_tool("delete_user", delete_user)

        # Register risk profiles
        orchestrator.register_risk_profile(RiskProfile(
            tool_name="delete_user",
            risk_level=RiskLevel.HIGH,
            governance_mode=GovernanceMode.PRE_EMPTIVE,
            predicate=check_admin_access,
        ))

        # Submit governed futures
        future = await orchestrator.submit("delete_user", {"user_id": 123})
        result = await future  # GovernedResult
    """

    def __init__(
        self,
        audit_trail: AuditTrail | None = None,
        default_timeout: float = 30.0,
    ) -> None:
        self._executor = AsyncExecutor(default_timeout=default_timeout)
        self._predicate = GovernancePredicate()
        self._mediator = ResultMediator()
        self._audit_trail = audit_trail or AuditTrail()
        self._active_futures: dict[str, GovernedFuture] = {}

        # Stats
        self._submissions: int = 0
        self._completed: int = 0
        self._blocked: int = 0

    def register_tool(self, name: str, fn: Any) -> None:
        """Register a tool (async callable) with the executor."""
        self._executor.registry.register(name, fn)

    def register_risk_profile(self, profile: RiskProfile) -> None:
        """Register a risk profile for a tool."""
        self._predicate.register_profile(profile)

    def register_global_predicate(self, predicate: Any) -> None:
        """Register a global governance predicate."""
        self._predicate.register_global_predicate(predicate)

    async def submit(
        self,
        tool_name: str,
        params: dict[str, Any],
        context: dict[str, Any] | None = None,
        agent_id: str = "default",
        governance_mode: GovernanceMode | None = None,
    ) -> GovernedFuture:
        """Submit a tool call as a governed future.

        The governance mode is determined by the tool's risk profile
        unless explicitly overridden.

        Args:
            tool_name: Tool to call
            params: Tool call parameters
            context: Additional context for governance evaluation
            agent_id: Agent submitting the call
            governance_mode: Override the tool's default governance mode

        Returns:
            GovernedFuture that resolves to GovernedResult when awaited
        """
        self._submissions += 1

        # Determine governance mode
        if governance_mode is None:
            governance_mode = self._predicate.get_governance_mode(tool_name)

        call_id = uuid.uuid4().hex[:12]

        future = GovernedFuture(
            call_id=call_id,
            tool_name=tool_name,
            governance_mode=governance_mode,
            governance_predicate=self._predicate,
            executor=self._executor,
            mediator=self._mediator,
            audit_trail=self._audit_trail,
            tool_params=params,
            context=context,
            agent_id=agent_id,
        )

        self._active_futures[call_id] = future
        return future

    async def submit_and_resolve(
        self,
        tool_name: str,
        params: dict[str, Any],
        context: dict[str, Any] | None = None,
        agent_id: str = "default",
        governance_mode: GovernanceMode | None = None,
    ) -> GovernedResult:
        """Submit a tool call and immediately resolve it.

        Convenience method for one-shot calls.
        """
        future = await self.submit(tool_name, params, context, agent_id, governance_mode)
        result = await future
        self._completed += 1
        if result.blocked:
            self._blocked += 1
        return result

    async def submit_many(
        self,
        calls: list[dict[str, Any]],
        context: dict[str, Any] | None = None,
        agent_id: str = "default",
    ) -> list[GovernedFuture]:
        """Submit multiple governed futures concurrently.

        Each call dict should have 'tool_name', 'params', and optionally
        'governance_mode'.
        """
        futures = []
        for call in calls:
            future = await self.submit(
                tool_name=call["tool_name"],
                params=call.get("params", {}),
                context=context,
                agent_id=agent_id,
                governance_mode=call.get("governance_mode"),
            )
            futures.append(future)
        return futures

    async def resolve_all(self, futures: list[GovernedFuture]) -> list[GovernedResult]:
        """Resolve multiple governed futures concurrently."""
        results = await asyncio.gather(*[f._resolve() for f in futures])
        for result in results:
            self._completed += 1
            if result.blocked:
                self._blocked += 1
        return list(results)

    def get_audit_trail(self) -> AuditTrail:
        """Get the audit trail for compliance reporting."""
        return self._audit_trail

    @property
    def stats(self) -> dict[str, Any]:
        return {
            "submissions": self._submissions,
            "completed": self._completed,
            "blocked": self._blocked,
            "active_futures": len(self._active_futures),
            "governance_predicate": self._predicate.stats,
            "executor": self._executor.stats,
            "audit_stats": self._audit_trail.compute_stats(),
        }
