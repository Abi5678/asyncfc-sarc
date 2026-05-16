"""
Tests for GovernedFuture and GovernedFutureOrchestrator — Core integration.
"""

import asyncio
import time
import pytest

from asyncfc_sarc.governance_predicate import (
    GovernanceDecision,
    GovernanceMode,
    GovernancePredicate,
    RiskLevel,
    RiskProfile,
)
from asyncfc_sarc.async_executor import AsyncExecutor, ToolCall, ToolResult, ToolRegistry
from asyncfc_sarc.result_mediator import GovernedResult, ResultMediator
from asyncfc_sarc.audit_trail import AuditTrail
from asyncfc_sarc.governed_future import GovernedFuture, GovernedFutureOrchestrator


# ---------------------------------------------------------------------------
# Helper tools
# ---------------------------------------------------------------------------

async def tool_read(key: str = "default") -> dict:
    """Low-risk read tool."""
    await asyncio.sleep(0.02)
    return {"key": key, "value": "data"}


async def tool_api_call(endpoint: str = "/api/test", data: dict = None) -> dict:
    """Medium-risk API call tool."""
    await asyncio.sleep(0.05)
    return {"endpoint": endpoint, "status": 200, "data": data}


async def tool_delete(resource: str = "unknown", confirm: bool = False) -> dict:
    """High-risk delete tool."""
    await asyncio.sleep(0.03)
    if not confirm:
        return {"error": "confirmation_required"}
    return {"deleted": resource}


async def tool_payment(amount: float = 0, recipient: str = "") -> dict:
    """High-risk payment tool."""
    await asyncio.sleep(0.04)
    return {"payment_id": "pay-123", "amount": amount, "recipient": recipient}


# ---------------------------------------------------------------------------
# Helper predicates
# ---------------------------------------------------------------------------

def allow_all(context):
    return GovernanceDecision.ALLOW, {"policy": "allow_all"}


def block_all(context):
    return GovernanceDecision.BLOCK, {"policy": "block_all"}


def budget_predicate(context):
    """Allow payments up to $500, block above."""
    amount = context.get("_tool_params", {}).get("amount", 0)
    if amount <= 500:
        return GovernanceDecision.ALLOW, {"amount": amount, "limit": 500}
    return GovernanceDecision.BLOCK, {"amount": amount, "limit": 500, "reason": "over_limit"}


def confirm_predicate(context):
    """Require confirmation for deletes."""
    confirm = context.get("_tool_params", {}).get("confirm", False)
    if confirm:
        return GovernanceDecision.ALLOW, {"confirmed": True}
    return GovernanceDecision.BLOCK, {"reason": "confirmation_required"}


# ---------------------------------------------------------------------------
# Tests: GovernedFutureOrchestrator
# ---------------------------------------------------------------------------

class TestGovernedFutureOrchestrator:
    @pytest.mark.asyncio
    async def test_low_risk_post_hoc(self):
        """Low-risk tool uses post-hoc governance (audit only)."""
        orch = GovernedFutureOrchestrator()
        orch.register_tool("read", tool_read)
        orch.register_risk_profile(RiskProfile(
            tool_name="read",
            risk_level=RiskLevel.LOW,
            governance_mode=GovernanceMode.POST_HOC,
            predicate=allow_all,
        ))

        result = await orch.submit_and_resolve("read", {"key": "test_key"})
        assert result.executed
        assert result.success
        assert result.governance_mode == GovernanceMode.POST_HOC

    @pytest.mark.asyncio
    async def test_high_risk_pre_emptive_allow(self):
        """High-risk tool with pre-emptive governance, allowed."""
        orch = GovernedFutureOrchestrator()
        orch.register_tool("delete", tool_delete)
        orch.register_risk_profile(RiskProfile(
            tool_name="delete",
            risk_level=RiskLevel.HIGH,
            governance_mode=GovernanceMode.PRE_EMPTIVE,
            predicate=allow_all,
        ))

        result = await orch.submit_and_resolve("delete", {"resource": "file.txt", "confirm": True})
        assert result.executed
        assert result.governance_mode == GovernanceMode.PRE_EMPTIVE

    @pytest.mark.asyncio
    async def test_high_risk_pre_emptive_block(self):
        """High-risk tool with pre-emptive governance, blocked."""
        orch = GovernedFutureOrchestrator()
        orch.register_tool("delete", tool_delete)
        orch.register_risk_profile(RiskProfile(
            tool_name="delete",
            risk_level=RiskLevel.HIGH,
            governance_mode=GovernanceMode.PRE_EMPTIVE,
            predicate=block_all,
        ))

        result = await orch.submit_and_resolve("delete", {"resource": "file.txt"})
        assert result.blocked
        assert not result.executed or result.governance_decision == GovernanceDecision.BLOCK

    @pytest.mark.asyncio
    async def test_medium_risk_concurrent(self):
        """Medium-risk tool uses concurrent governance."""
        orch = GovernedFutureOrchestrator()
        orch.register_tool("api_call", tool_api_call)
        orch.register_risk_profile(RiskProfile(
            tool_name="api_call",
            risk_level=RiskLevel.MEDIUM,
            governance_mode=GovernanceMode.CONCURRENT,
            predicate=allow_all,
        ))

        result = await orch.submit_and_resolve("api_call", {"endpoint": "/users"})
        assert result.executed
        assert result.governance_mode == GovernanceMode.CONCURRENT

    @pytest.mark.asyncio
    async def test_budget_constraint(self):
        """Payment tool with budget constraint."""
        orch = GovernedFutureOrchestrator()
        orch.register_tool("payment", tool_payment)
        orch.register_risk_profile(RiskProfile(
            tool_name="payment",
            risk_level=RiskLevel.HIGH,
            governance_mode=GovernanceMode.PRE_EMPTIVE,
            predicate=budget_predicate,
        ))

        # Under budget: allow
        result1 = await orch.submit_and_resolve("payment", {"amount": 300, "recipient": "alice"})
        assert result1.governance_decision == GovernanceDecision.ALLOW

        # Over budget: block
        result2 = await orch.submit_and_resolve("payment", {"amount": 1000, "recipient": "bob"})
        assert result2.governance_decision == GovernanceDecision.BLOCK

    @pytest.mark.asyncio
    async def test_confirm_constraint(self):
        """Delete tool with confirmation requirement."""
        orch = GovernedFutureOrchestrator()
        orch.register_tool("delete", tool_delete)
        orch.register_risk_profile(RiskProfile(
            tool_name="delete",
            risk_level=RiskLevel.HIGH,
            governance_mode=GovernanceMode.PRE_EMPTIVE,
            predicate=confirm_predicate,
        ))

        # Without confirmation: block
        result1 = await orch.submit_and_resolve("delete", {"resource": "db"})
        assert result1.governance_decision == GovernanceDecision.BLOCK

        # With confirmation: allow
        result2 = await orch.submit_and_resolve("delete", {"resource": "db", "confirm": True})
        assert result2.governance_decision == GovernanceDecision.ALLOW

    @pytest.mark.asyncio
    async def test_concurrent_submissions(self):
        """Submit multiple governed futures concurrently."""
        orch = GovernedFutureOrchestrator()
        orch.register_tool("read", tool_read)
        orch.register_tool("api_call", tool_api_call)
        orch.register_risk_profile(RiskProfile(
            tool_name="read",
            risk_level=RiskLevel.LOW,
            governance_mode=GovernanceMode.POST_HOC,
            predicate=allow_all,
        ))
        orch.register_risk_profile(RiskProfile(
            tool_name="api_call",
            risk_level=RiskLevel.MEDIUM,
            governance_mode=GovernanceMode.CONCURRENT,
            predicate=allow_all,
        ))

        futures = await orch.submit_many([
            {"tool_name": "read", "params": {"key": "k1"}},
            {"tool_name": "read", "params": {"key": "k2"}},
            {"tool_name": "api_call", "params": {"endpoint": "/a"}},
            {"tool_name": "api_call", "params": {"endpoint": "/b"}},
        ])

        results = await orch.resolve_all(futures)
        assert len(results) == 4
        assert all(r.executed for r in results)

    @pytest.mark.asyncio
    async def test_audit_trail_populated(self):
        """Audit trail records all governance decisions."""
        orch = GovernedFutureOrchestrator()
        orch.register_tool("read", tool_read)
        orch.register_tool("payment", tool_payment)
        orch.register_risk_profile(RiskProfile(
            tool_name="read",
            risk_level=RiskLevel.LOW,
            governance_mode=GovernanceMode.POST_HOC,
            predicate=allow_all,
        ))
        orch.register_risk_profile(RiskProfile(
            tool_name="payment",
            risk_level=RiskLevel.HIGH,
            governance_mode=GovernanceMode.PRE_EMPTIVE,
            predicate=budget_predicate,
        ))

        await orch.submit_and_resolve("read", {"key": "test"})
        await orch.submit_and_resolve("payment", {"amount": 100})
        await orch.submit_and_resolve("payment", {"amount": 999})

        trail = orch.get_audit_trail()
        entries = trail.get_entries()
        assert len(entries) == 3

        # Verify integrity
        assert trail.verify_integrity()

        # Verify different modes
        modes = {e.governance_mode for e in entries}
        assert GovernanceMode.POST_HOC in modes
        assert GovernanceMode.PRE_EMPTIVE in modes

    @pytest.mark.asyncio
    async def test_concurrent_overhead_lower_than_pre_emptive(self):
        """Concurrent governance should have lower overhead than pre-emptive."""
        import time

        orch = GovernedFutureOrchestrator()
        orch.register_tool("api_call", tool_api_call)
        orch.register_tool("payment", tool_payment)

        # Slow governance predicate to simulate realistic overhead
        def slow_predicate(ctx):
            time.sleep(0.05)  # 50ms governance evaluation
            return GovernanceDecision.ALLOW, {"slow_check": True}

        orch.register_risk_profile(RiskProfile(
            tool_name="api_call",
            risk_level=RiskLevel.MEDIUM,
            governance_mode=GovernanceMode.CONCURRENT,
            predicate=slow_predicate,
        ))
        orch.register_risk_profile(RiskProfile(
            tool_name="payment",
            risk_level=RiskLevel.HIGH,
            governance_mode=GovernanceMode.PRE_EMPTIVE,
            predicate=slow_predicate,
        ))

        # Concurrent: governance runs in parallel with tool
        r_concurrent = await orch.submit_and_resolve("api_call", {"endpoint": "/test"})
        # Pre-emptive: governance blocks, then tool runs
        r_pre_emptive = await orch.submit_and_resolve("payment", {"amount": 100})

        trail = orch.get_audit_trail()
        overheads = trail.compute_overhead_by_mode()

        # Concurrent overhead should be significantly lower than pre-emptive
        assert overheads.get("concurrent", float("inf")) < overheads.get("pre_emptive", 0)

    @pytest.mark.asyncio
    async def test_unknown_tool_blocks(self):
        """Unknown tools should be blocked (safe default)."""
        orch = GovernedFutureOrchestrator()
        result = await orch.submit_and_resolve("unknown_tool", {})
        assert result.governance_decision == GovernanceDecision.BLOCK

    @pytest.mark.asyncio
    async def test_stats(self):
        """Orchestrator tracks submission stats."""
        orch = GovernedFutureOrchestrator()
        orch.register_tool("read", tool_read)
        orch.register_risk_profile(RiskProfile(
            tool_name="read",
            risk_level=RiskLevel.LOW,
            governance_mode=GovernanceMode.POST_HOC,
            predicate=allow_all,
        ))

        await orch.submit_and_resolve("read", {"key": "k"})

        stats = orch.stats
        assert stats["submissions"] == 1
        assert stats["completed"] == 1
