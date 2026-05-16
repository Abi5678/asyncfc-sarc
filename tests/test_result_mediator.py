"""
Tests for ResultMediator — Governance + execution resolution.
"""

import asyncio
import time
import pytest

from asyncfc_sarc.governance_predicate import GovernanceDecision, GovernanceMode
from asyncfc_sarc.async_executor import ToolResult
from asyncfc_sarc.result_mediator import GovernedResult, ResultMediator


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_tool_result(call_id: str = "test", success: bool = True, duration_ms: float = 50.0) -> ToolResult:
    return ToolResult(
        call_id=call_id,
        tool_name="test_tool",
        result={"status": "ok"} if success else None,
        error=None if success else "failed",
        success=success,
        started_at=time.time() - duration_ms / 1000,
        completed_at=time.time(),
        duration_ms=duration_ms,
    )


async def make_governance_future(
    decision: GovernanceDecision,
    details: dict | None = None,
    delay: float = 0.0,
) -> asyncio.Future:
    loop = asyncio.get_running_loop()
    future = loop.create_future()
    await asyncio.sleep(delay)
    future.set_result((decision, details or {}))
    return future


# ---------------------------------------------------------------------------
# Tests: GovernedResult
# ---------------------------------------------------------------------------

class TestGovernedResult:
    def test_success_property(self):
        result = GovernedResult(
            call_id="test",
            tool_name="test_tool",
            governance_decision=GovernanceDecision.ALLOW,
            governance_mode=GovernanceMode.PRE_EMPTIVE,
            tool_result=make_tool_result(),
            executed=True,
        )
        assert result.success
        assert result.result == {"status": "ok"}

    def test_blocked_result(self):
        result = GovernedResult(
            call_id="test",
            tool_name="test_tool",
            governance_decision=GovernanceDecision.BLOCK,
            governance_mode=GovernanceMode.PRE_EMPTIVE,
            blocked=True,
        )
        assert not result.success
        assert result.result is None

    def test_to_dict(self):
        result = GovernedResult(
            call_id="test",
            tool_name="test_tool",
            governance_decision=GovernanceDecision.ALLOW,
            governance_mode=GovernanceMode.CONCURRENT,
            governance_overhead_ms=5.0,
            tool_result=make_tool_result(),
            executed=True,
        )
        d = result.to_dict()
        assert d["governance_decision"] == "allow"
        assert d["governance_mode"] == "concurrent"
        assert d["executed"] is True


# ---------------------------------------------------------------------------
# Tests: ResultMediator
# ---------------------------------------------------------------------------

class TestResultMediator:
    @pytest.mark.asyncio
    async def test_mediate_pre_emptive_allow(self):
        mediator = ResultMediator()
        loop = asyncio.get_running_loop()

        gov_future = loop.create_future()
        gov_future.set_result((GovernanceDecision.ALLOW, {"checked": True}))
        tool_future = loop.create_future()
        tool_future.set_result(make_tool_result())

        result = await mediator.mediate(
            call_id="test",
            tool_name="test_tool",
            governance_mode=GovernanceMode.PRE_EMPTIVE,
            governance_future=gov_future,
            tool_future=tool_future,
            governance_start=time.time() - 0.01,
        )

        assert result.executed
        assert not result.blocked
        assert result.governance_decision == GovernanceDecision.ALLOW

    @pytest.mark.asyncio
    async def test_mediate_pre_emptive_block(self):
        mediator = ResultMediator()
        loop = asyncio.get_running_loop()

        gov_future = loop.create_future()
        gov_future.set_result((GovernanceDecision.BLOCK, {"reason": "policy"}))
        tool_future = loop.create_future()
        tool_future.set_result(make_tool_result(success=False))

        result = await mediator.mediate(
            call_id="test",
            tool_name="test_tool",
            governance_mode=GovernanceMode.PRE_EMPTIVE,
            governance_future=gov_future,
            tool_future=tool_future,
            governance_start=time.time() - 0.01,
        )

        assert result.blocked
        assert not result.executed or result.governance_decision == GovernanceDecision.BLOCK

    @pytest.mark.asyncio
    async def test_mediate_concurrent_allow(self):
        mediator = ResultMediator()
        loop = asyncio.get_running_loop()

        gov_future = loop.create_future()
        gov_future.set_result((GovernanceDecision.ALLOW, {"concurrent": True}))
        tool_future = loop.create_future()
        tool_future.set_result(make_tool_result(duration_ms=20.0))

        start = time.time() - 0.015
        result = await mediator.mediate(
            call_id="test",
            tool_name="test_tool",
            governance_mode=GovernanceMode.CONCURRENT,
            governance_future=gov_future,
            tool_future=tool_future,
            governance_start=start,
        )

        assert result.executed
        assert not result.blocked
        assert result.governance_mode == GovernanceMode.CONCURRENT
        # Concurrent governance overhead should be near zero when governance is fast
        assert result.governance_overhead_ms < 100  # Should be very low

    @pytest.mark.asyncio
    async def test_mediate_concurrent_block_still_executed(self):
        """In concurrent mode, tool executes even if governance blocks."""
        mediator = ResultMediator()
        loop = asyncio.get_running_loop()

        gov_future = loop.create_future()
        gov_future.set_result((GovernanceDecision.BLOCK, {"policy": "no"}))
        tool_future = loop.create_future()
        tool_future.set_result(make_tool_result())

        result = await mediator.mediate(
            call_id="test",
            tool_name="test_tool",
            governance_mode=GovernanceMode.CONCURRENT,
            governance_future=gov_future,
            tool_future=tool_future,
            governance_start=time.time() - 0.01,
        )

        # Tool executed (concurrent), but governance blocked
        assert result.executed  # Tool already ran
        assert result.blocked  # But governance said block
        assert result.governance_decision == GovernanceDecision.BLOCK

    @pytest.mark.asyncio
    async def test_mediate_post_hoc_always_executes(self):
        """In post-hoc mode, tool always executes regardless of governance."""
        mediator = ResultMediator()
        loop = asyncio.get_running_loop()

        gov_future = loop.create_future()
        gov_future.set_result((GovernanceDecision.BLOCK, {"policy": "no"}))
        tool_future = loop.create_future()
        tool_future.set_result(make_tool_result())

        result = await mediator.mediate(
            call_id="test",
            tool_name="test_tool",
            governance_mode=GovernanceMode.POST_HOC,
            governance_future=gov_future,
            tool_future=tool_future,
            governance_start=time.time() - 0.01,
        )

        # Tool always executes in post-hoc
        assert result.executed
        assert not result.blocked  # Post-hoc doesn't block (audit only)

    @pytest.mark.asyncio
    async def test_mediate_sync_baseline(self):
        """Test the synchronous baseline for benchmarking."""
        mediator = ResultMediator()
        loop = asyncio.get_running_loop()

        gov_future = loop.create_future()
        gov_future.set_result((GovernanceDecision.ALLOW, {"checked": True}))
        tool_future = loop.create_future()
        tool_future.set_result(make_tool_result())

        result = await mediator.mediate_sync_baseline(
            call_id="test",
            tool_name="test_tool",
            governance_future=gov_future,
            tool_future=tool_future,
            governance_start=time.time() - 0.01,
        )

        assert result.executed
        assert result.governance_mode == GovernanceMode.PRE_EMPTIVE
