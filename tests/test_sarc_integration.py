"""
Tests for SARC Integration Bridge.
"""

import pytest

from asyncfc_sarc.governance_predicate import (
    GovernanceDecision,
    GovernanceMode,
    RiskLevel,
)
from asyncfc_sarc.sarc_integration import (
    SARCPolicyBridge,
    SARC_AVAILABLE,
    constraint_class_to_risk_level,
    verification_point_to_governance_mode,
    response_protocol_to_decision,
)


# ---------------------------------------------------------------------------
# Tests: Mapping functions (these work regardless of SARC availability)
# ---------------------------------------------------------------------------

class TestMappings:
    def test_constraint_class_to_risk_level_no_sarc(self):
        """Without SARC, default to HIGH (safest)."""
        result = constraint_class_to_risk_level(None)
        assert result == RiskLevel.HIGH

    def test_verification_point_to_governance_mode_no_sarc(self):
        """Without SARC, default to PRE_EMPTIVE (safest)."""
        result = verification_point_to_governance_mode(None)
        assert result == GovernanceMode.PRE_EMPTIVE

    def test_response_protocol_to_decision_no_sarc(self):
        """Without SARC, default to BLOCK."""
        result = response_protocol_to_decision(None)
        assert result == GovernanceDecision.BLOCK

    @pytest.mark.skipif(not SARC_AVAILABLE, reason="SARC not available")
    def test_hard_pre_action_maps_high_pre_emptive(self):
        from sarc import ConstraintClass, VerificationPoint
        assert constraint_class_to_risk_level(ConstraintClass.HARD, VerificationPoint.PRE_ACTION) == RiskLevel.HIGH
        assert verification_point_to_governance_mode(VerificationPoint.PRE_ACTION, ConstraintClass.HARD) == GovernanceMode.PRE_EMPTIVE

    @pytest.mark.skipif(not SARC_AVAILABLE, reason="SARC not available")
    def test_soft_post_action_maps_low_post_hoc(self):
        from sarc import ConstraintClass, VerificationPoint
        assert constraint_class_to_risk_level(ConstraintClass.SOFT, VerificationPoint.POST_ACTION) == RiskLevel.LOW
        assert verification_point_to_governance_mode(VerificationPoint.POST_ACTION) == GovernanceMode.POST_HOC

    @pytest.mark.skipif(not SARC_AVAILABLE, reason="SARC not available")
    def test_soft_pre_action_maps_medium_concurrent(self):
        from sarc import ConstraintClass, VerificationPoint
        assert constraint_class_to_risk_level(ConstraintClass.SOFT, VerificationPoint.PRE_ACTION) == RiskLevel.MEDIUM
        assert verification_point_to_governance_mode(VerificationPoint.PRE_ACTION, ConstraintClass.SOFT) == GovernanceMode.CONCURRENT

    @pytest.mark.skipif(not SARC_AVAILABLE, reason="SARC not available")
    def test_action_time_maps_concurrent(self):
        from sarc import VerificationPoint
        assert verification_point_to_governance_mode(VerificationPoint.ACTION_TIME) == GovernanceMode.CONCURRENT

    @pytest.mark.skipif(not SARC_AVAILABLE, reason="SARC not available")
    def test_response_protocol_mapping(self):
        from sarc import ResponseProtocol
        assert response_protocol_to_decision(ResponseProtocol.BLOCK) == GovernanceDecision.BLOCK
        assert response_protocol_to_decision(ResponseProtocol.THROTTLE) == GovernanceDecision.THROTTLE
        assert response_protocol_to_decision(ResponseProtocol.ESCALATE) == GovernanceDecision.ESCALATE
        assert response_protocol_to_decision(ResponseProtocol.LOG_AND_CONTINUE) == GovernanceDecision.AUDIT_ONLY


# ---------------------------------------------------------------------------
# Tests: SARCPolicyBridge
# ---------------------------------------------------------------------------

class TestSARCPolicyBridge:
    def test_bridge_without_sarc_raises_on_convert(self):
        bridge = SARCPolicyBridge()
        with pytest.raises(ValueError, match="No SARC registry"):
            bridge.convert_profiles()

    @pytest.mark.skipif(not SARC_AVAILABLE, reason="SARC not available")
    def test_bridge_convert_profiles(self):
        from sarc import (
            ConstraintClass,
            ConstraintRegistry,
            ConstraintSource,
            ResponseProtocol,
            VerificationPoint,
        )

        registry = ConstraintRegistry()
        registry.register(ConstraintSpec(
            name="test_constraint",
            description="Test",
            source=ConstraintSource.ORGANIZATIONAL,
            constraint_class=ConstraintClass.HARD,
            predicate=lambda ctx: (True, {}),
            verification_point=VerificationPoint.PRE_ACTION,
            response_protocol=ResponseProtocol.BLOCK,
        ))

        bridge = SARCPolicyBridge(registry)
        profiles = bridge.get_profiles()

        assert len(profiles) == 1
        assert profiles[0].tool_name == "test_constraint"
        assert profiles[0].risk_level == RiskLevel.HIGH
        assert profiles[0].governance_mode == GovernanceMode.PRE_EMPTIVE

    @pytest.mark.skipif(not SARC_AVAILABLE, reason="SARC not available")
    def test_bridge_conversion_log(self):
        from sarc import (
            ConstraintClass,
            ConstraintRegistry,
            ConstraintSource,
            ResponseProtocol,
            VerificationPoint,
        )

        registry = ConstraintRegistry()
        registry.register(ConstraintSpec(
            name="soft_check",
            description="Soft check",
            source=ConstraintSource.OPERATIONAL,
            constraint_class=ConstraintClass.SOFT,
            predicate=lambda ctx: (True, {}),
            verification_point=VerificationPoint.POST_ACTION,
            response_protocol=ResponseProtocol.LOG_AND_CONTINUE,
        ))

        bridge = SARCPolicyBridge(registry)
        log = bridge.get_conversion_log()

        assert len(log) == 1
        assert log[0]["constraint_name"] == "soft_check"
        assert log[0]["mapped_risk_level"] == "low"
        assert log[0]["mapped_governance_mode"] == "post_hoc"

    @pytest.mark.skipif(not SARC_AVAILABLE, reason="SARC not available")
    def test_create_default_registry(self):
        registry = SARCPolicyBridge.create_default_registry()
        assert len(registry) == 3  # budget_limit, rate_limit, data_access_audit

        bridge = SARCPolicyBridge(registry)
        profiles = bridge.get_profiles()
        assert len(profiles) == 3

        # Verify the risk-level mappings
        modes = {p.tool_name: p.governance_mode for p in profiles}
        assert modes["budget_limit"] == GovernanceMode.PRE_EMPTIVE
        assert modes["rate_limit"] == GovernanceMode.CONCURRENT
        assert modes["data_access_audit"] == GovernanceMode.POST_HOC

    @pytest.mark.skipif(not SARC_AVAILABLE, reason="SARC not available")
    def test_bridge_predicate_evaluation(self):
        """Test that bridged predicates produce correct governance decisions."""
        from sarc import (
            ConstraintClass,
            ConstraintRegistry,
            ConstraintSource,
            ResponseProtocol,
            VerificationPoint,
        )

        registry = ConstraintRegistry()

        # Predicate that checks amount
        def budget_check(context):
            amount = context.get("_action_params", {}).get("amount", 0)
            return amount <= 100, {"amount": amount}

        registry.register(ConstraintSpec(
            name="budget_check",
            description="Budget check",
            source=ConstraintSource.REGULATORY,
            constraint_class=ConstraintClass.HARD,
            predicate=budget_check,
            verification_point=VerificationPoint.PRE_ACTION,
            response_protocol=ResponseProtocol.BLOCK,
        ))

        bridge = SARCPolicyBridge(registry)
        profiles = bridge.get_profiles()
        predicate = profiles[0].predicate

        # Under budget: allow
        decision, details = predicate({
            "_tool_name": "budget_check",
            "_tool_params": {"amount": 50},
        })
        assert decision == GovernanceDecision.ALLOW

        # Over budget: block
        decision2, details2 = predicate({
            "_tool_name": "budget_check",
            "_tool_params": {"amount": 200},
        })
        assert decision2 == GovernanceDecision.BLOCK


# Need this import for ConstraintSpec
if SARC_AVAILABLE:
    from sarc import ConstraintSpec
