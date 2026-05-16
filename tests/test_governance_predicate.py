"""
Tests for GovernancePredicate — Risk-stratified policy enforcement.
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


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def allow_predicate(context):
    """Always allows."""
    return GovernanceDecision.ALLOW, {"reason": "always_allow"}


def block_predicate(context):
    """Always blocks."""
    return GovernanceDecision.BLOCK, {"reason": "always_block"}


def throttle_predicate(context):
    """Always throttles."""
    return GovernanceDecision.THROTTLE, {"reason": "always_throttle"}


def context_dependent_predicate(context):
    """Allows if amount <= 100, throttles if <= 500, blocks otherwise."""
    amount = context.get("_tool_params", {}).get("amount", 0)
    if amount <= 100:
        return GovernanceDecision.ALLOW, {"amount": amount, "decision": "allow"}
    elif amount <= 500:
        return GovernanceDecision.THROTTLE, {"amount": amount, "decision": "throttle"}
    else:
        return GovernanceDecision.BLOCK, {"amount": amount, "decision": "block"}


# ---------------------------------------------------------------------------
# Tests: RiskProfile
# ---------------------------------------------------------------------------

class TestRiskProfile:
    def test_default_mode_for_risk(self):
        assert RiskProfile.default_mode_for_risk(RiskLevel.HIGH) == GovernanceMode.PRE_EMPTIVE
        assert RiskProfile.default_mode_for_risk(RiskLevel.MEDIUM) == GovernanceMode.CONCURRENT
        assert RiskProfile.default_mode_for_risk(RiskLevel.LOW) == GovernanceMode.POST_HOC

    def test_high_risk_with_pre_emptive_no_warning(self):
        profile = RiskProfile(
            tool_name="delete_db",
            risk_level=RiskLevel.HIGH,
            governance_mode=GovernanceMode.PRE_EMPTIVE,
            predicate=block_predicate,
        )
        assert profile.governance_mode == GovernanceMode.PRE_EMPTIVE

    def test_high_risk_with_concurrent_warns(self):
        with pytest.warns(UserWarning, match="High-risk"):
            RiskProfile(
                tool_name="delete_db",
                risk_level=RiskLevel.HIGH,
                governance_mode=GovernanceMode.CONCURRENT,
                predicate=block_predicate,
            )

    def test_low_risk_with_pre_emptive_warns(self):
        with pytest.warns(UserWarning, match="Low-risk"):
            RiskProfile(
                tool_name="health_check",
                risk_level=RiskLevel.LOW,
                governance_mode=GovernanceMode.PRE_EMPTIVE,
                predicate=allow_predicate,
            )


# ---------------------------------------------------------------------------
# Tests: GovernancePredicate
# ---------------------------------------------------------------------------

class TestGovernancePredicate:
    @pytest.mark.asyncio
    async def test_evaluate_allow(self):
        gp = GovernancePredicate()
        gp.register_profile(RiskProfile(
            tool_name="read_cache",
            risk_level=RiskLevel.LOW,
            governance_mode=GovernanceMode.POST_HOC,
            predicate=allow_predicate,
        ))
        decision, details = await gp.evaluate("read_cache", {"key": "x"})
        assert decision == GovernanceDecision.ALLOW

    @pytest.mark.asyncio
    async def test_evaluate_block(self):
        gp = GovernancePredicate()
        gp.register_profile(RiskProfile(
            tool_name="delete_all",
            risk_level=RiskLevel.HIGH,
            governance_mode=GovernanceMode.PRE_EMPTIVE,
            predicate=block_predicate,
        ))
        decision, details = await gp.evaluate("delete_all", {})
        assert decision == GovernanceDecision.BLOCK

    @pytest.mark.asyncio
    async def test_evaluate_unknown_tool_blocks(self):
        gp = GovernancePredicate()
        decision, details = await gp.evaluate("unknown_tool", {})
        assert decision == GovernanceDecision.BLOCK
        assert details.get("reason") == "no_profile_registered"

    @pytest.mark.asyncio
    async def test_context_dependent_evaluation(self):
        gp = GovernancePredicate()
        gp.register_profile(RiskProfile(
            tool_name="payment",
            risk_level=RiskLevel.HIGH,
            governance_mode=GovernanceMode.PRE_EMPTIVE,
            predicate=context_dependent_predicate,
        ))

        # Allow small amounts
        d1, _ = await gp.evaluate("payment", {"amount": 50})
        assert d1 == GovernanceDecision.ALLOW

        # Throttle medium amounts
        d2, _ = await gp.evaluate("payment", {"amount": 300})
        assert d2 == GovernanceDecision.THROTTLE

        # Block large amounts
        d3, _ = await gp.evaluate("payment", {"amount": 1000})
        assert d3 == GovernanceDecision.BLOCK

    @pytest.mark.asyncio
    async def test_global_predicate_block_overrides(self):
        gp = GovernancePredicate()
        gp.register_profile(RiskProfile(
            tool_name="payment",
            risk_level=RiskLevel.MEDIUM,
            governance_mode=GovernanceMode.CONCURRENT,
            predicate=allow_predicate,
        ))
        # Global predicate blocks everything
        gp.register_global_predicate(lambda ctx: (GovernanceDecision.BLOCK, {"global_block": True}))

        decision, details = await gp.evaluate("payment", {})
        assert decision == GovernanceDecision.BLOCK
        assert any(e["type"] == "global" for e in details["evaluations"])

    @pytest.mark.asyncio
    async def test_global_predicate_allow_passes_through(self):
        gp = GovernancePredicate()
        gp.register_profile(RiskProfile(
            tool_name="payment",
            risk_level=RiskLevel.MEDIUM,
            governance_mode=GovernanceMode.CONCURRENT,
            predicate=block_predicate,
        ))
        # Global predicate allows everything
        gp.register_global_predicate(lambda ctx: (GovernanceDecision.ALLOW, {"global_allow": True}))

        # Tool-specific predicate still blocks
        decision, details = await gp.evaluate("payment", {})
        assert decision == GovernanceDecision.BLOCK

    def test_get_governance_mode(self):
        gp = GovernancePredicate()
        gp.register_profile(RiskProfile(
            tool_name="test_tool",
            risk_level=RiskLevel.MEDIUM,
            governance_mode=GovernanceMode.CONCURRENT,
            predicate=allow_predicate,
        ))
        assert gp.get_governance_mode("test_tool") == GovernanceMode.CONCURRENT
        assert gp.get_governance_mode("unknown") == GovernanceMode.PRE_EMPTIVE  # Safe default

    def test_stats(self):
        gp = GovernancePredicate()
        gp.register_profile(RiskProfile(
            tool_name="test_tool",
            risk_level=RiskLevel.LOW,
            governance_mode=GovernanceMode.POST_HOC,
            predicate=allow_predicate,
        ))
        stats = gp.stats
        assert stats["registered_tools"] == 1
        assert stats["total_evaluations"] == 0

    @pytest.mark.asyncio
    async def test_evaluation_timing(self):
        gp = GovernancePredicate()

        def slow_predicate(ctx):
            time.sleep(0.01)  # 10ms delay
            return GovernanceDecision.ALLOW, {"slow": True}

        gp.register_profile(RiskProfile(
            tool_name="slow_tool",
            risk_level=RiskLevel.MEDIUM,
            governance_mode=GovernanceMode.CONCURRENT,
            predicate=slow_predicate,
        ))

        _, details = await gp.evaluate("slow_tool", {})
        assert details["elapsed_ms"] >= 8  # At least ~10ms
