"""
SARC Integration Bridge — Connects SARC v0.1 Constraints to AsyncFC Governance.

This module bridges the existing SARC v0.1 prototype (constraint specs,
enforcement sites, audit) with the AsyncFC governed future system.

Key bridging:
  - SARC ConstraintSpec → AsyncFC RiskProfile
  - SARC VerificationPoint → AsyncFC GovernanceMode
  - SARC ConstraintClass → AsyncFC RiskLevel
  - SARC enforcement results → AsyncFC governance decisions

This allows governed futures to leverage SARC's constraint DSL while
adding the async execution model from AsyncFC.

Based on: SARC (arXiv:2605.07728) + AsyncFC (arXiv:2605.15077)
"""

from __future__ import annotations

import time
from typing import Any

from .governance_predicate import (
    GovernanceDecision,
    GovernanceMode,
    RiskLevel,
    RiskProfile,
)


# ---------------------------------------------------------------------------
# SARC import with fallback
# ---------------------------------------------------------------------------

try:
    from sarc import (
        ConstraintClass,
        ConstraintRegistry,
        ConstraintResult,
        ConstraintSource,
        ConstraintSpec,
        OperatingPoint,
        ResponseProtocol,
        VerificationPoint,
        PreActionGate,
        ActionMonitor,
        PostActionAuditor,
        EscalationRouter,
        GovernedAgentLoop,
    )
    SARC_AVAILABLE = True
except ImportError:
    SARC_AVAILABLE = False


# ---------------------------------------------------------------------------
# Mapping functions
# ---------------------------------------------------------------------------

def constraint_class_to_risk_level(
    constraint_class: Any,
    verification_point: Any = None,
) -> RiskLevel:
    """Map SARC ConstraintClass + VerificationPoint to RiskLevel.

    Mapping logic:
      - HARD + PRE_ACTION → HIGH (must block before execution)
      - HARD + ACTION_TIME → HIGH (monitor but still high risk)
      - SOFT + PRE_ACTION → MEDIUM (can throttle, concurrent governance)
      - SOFT + POST_ACTION → LOW (audit only)
      - Any + PERIODIC → LOW (background checks)
    """
    if not SARC_AVAILABLE:
        # Without SARC, default to HIGH (safest)
        return RiskLevel.HIGH

    if constraint_class == ConstraintClass.HARD:
        if verification_point == VerificationPoint.PERIODIC:
            return RiskLevel.MEDIUM
        return RiskLevel.HIGH
    else:  # SOFT
        if verification_point in (VerificationPoint.POST_ACTION, VerificationPoint.PERIODIC):
            return RiskLevel.LOW
        return RiskLevel.MEDIUM


def verification_point_to_governance_mode(
    verification_point: Any,
    constraint_class: Any = None,
) -> GovernanceMode:
    """Map SARC VerificationPoint to GovernanceMode.

    Mapping logic:
      - PRE_ACTION + HARD → PRE_EMPTIVE (governance must block)
      - PRE_ACTION + SOFT → CONCURRENT (governance runs parallel)
      - ACTION_TIME → CONCURRENT (monitoring runs during execution)
      - POST_ACTION → POST_HOC (audit after execution)
      - PERIODIC → POST_HOC (background checks)
    """
    if not SARC_AVAILABLE:
        return GovernanceMode.PRE_EMPTIVE  # Safe default

    if verification_point == VerificationPoint.PRE_ACTION:
        if constraint_class == ConstraintClass.HARD:
            return GovernanceMode.PRE_EMPTIVE
        return GovernanceMode.CONCURRENT
    elif verification_point == VerificationPoint.ACTION_TIME:
        return GovernanceMode.CONCURRENT
    elif verification_point in (VerificationPoint.POST_ACTION, VerificationPoint.PERIODIC):
        return GovernanceMode.POST_HOC
    return GovernanceMode.PRE_EMPTIVE


def response_protocol_to_decision(
    response_protocol: Any,
) -> GovernanceDecision:
    """Map SARC ResponseProtocol to GovernanceDecision."""
    if not SARC_AVAILABLE:
        return GovernanceDecision.BLOCK

    mapping = {
        ResponseProtocol.BLOCK: GovernanceDecision.BLOCK,
        ResponseProtocol.THROTTLE: GovernanceDecision.THROTTLE,
        ResponseProtocol.ESCALATE: GovernanceDecision.ESCALATE,
        ResponseProtocol.LOG_AND_CONTINUE: GovernanceDecision.AUDIT_ONLY,
        ResponseProtocol.ROLLBACK: GovernanceDecision.BLOCK,
    }
    return mapping.get(response_protocol, GovernanceDecision.BLOCK)


# ---------------------------------------------------------------------------
# SARC Policy Bridge
# ---------------------------------------------------------------------------

class SARCPolicyBridge:
    """Bridge between SARC constraint registry and AsyncFC governance predicate.

    This bridge:
      1. Reads SARC ConstraintSpecs from a ConstraintRegistry
      2. Converts them to AsyncFC RiskProfiles
      3. Creates governance predicates that evaluate SARC constraints
      4. Provides the mapping layer for governance decisions

    Usage:
        # Create SARC constraints
        registry = ConstraintRegistry()
        registry.register(budget_constraint)

        # Bridge to AsyncFC
        bridge = SARCPolicyBridge(registry)
        profiles = bridge.convert_profiles()

        # Use with GovernedFutureOrchestrator
        orchestrator = GovernedFutureOrchestrator()
        for profile in profiles:
            orchestrator.register_risk_profile(profile)
    """

    def __init__(self, sarc_registry: Any = None) -> None:
        """Initialize with an optional SARC ConstraintRegistry."""
        self._sarc_registry = sarc_registry
        self._profiles: list[RiskProfile] = []
        self._conversion_log: list[dict[str, Any]] = []

        if sarc_registry is not None:
            self.convert_profiles()

    def convert_profiles(self, sarc_registry: Any = None) -> list[RiskProfile]:
        """Convert all SARC ConstraintSpecs to AsyncFC RiskProfiles.

        Each SARC constraint becomes a RiskProfile with:
          - tool_name derived from the constraint name (with prefix mapping)
          - governance mode derived from verification point + constraint class
          - predicate that wraps the SARC constraint evaluation

        Returns list of RiskProfiles ready for GovernedFutureOrchestrator.
        """
        registry = sarc_registry or self._sarc_registry
        if registry is None:
            raise ValueError("No SARC registry provided")

        if not SARC_AVAILABLE:
            raise ImportError("SARC package not available")

        self._profiles.clear()
        self._conversion_log.clear()

        for spec in registry.all_constraints():
            risk_level = constraint_class_to_risk_level(
                spec.constraint_class, spec.verification_point
            )
            governance_mode = verification_point_to_governance_mode(
                spec.verification_point, spec.constraint_class
            )

            # Create a predicate that wraps SARC evaluation
            def make_predicate(sarc_spec: ConstraintSpec) -> Any:
                def predicate(context: dict[str, Any]) -> tuple[GovernanceDecision, dict[str, Any]]:
                    # Convert AsyncFC context to SARC context
                    sarc_context = {
                        **context,
                        "_action": context.get("_tool_name", "unknown"),
                        "_action_params": context.get("_tool_params", {}),
                    }
                    result = sarc_spec.evaluate(sarc_context)
                    if result.satisfied:
                        return GovernanceDecision.ALLOW, result.details
                    else:
                        decision = response_protocol_to_decision(result.response_protocol)
                        return decision, result.details
                return predicate

            profile = RiskProfile(
                tool_name=spec.name,
                risk_level=risk_level,
                governance_mode=governance_mode,
                predicate=make_predicate(spec),
                description=spec.description,
            )

            self._profiles.append(profile)
            self._conversion_log.append({
                "constraint_name": spec.name,
                "constraint_class": spec.constraint_class.value,
                "verification_point": spec.verification_point.value,
                "mapped_risk_level": risk_level.value,
                "mapped_governance_mode": governance_mode.value,
            })

        return list(self._profiles)

    def get_profiles(self) -> list[RiskProfile]:
        """Return the converted RiskProfiles."""
        return list(self._profiles)

    def get_conversion_log(self) -> list[dict[str, Any]]:
        """Return the conversion log for audit."""
        return list(self._conversion_log)

    @staticmethod
    def create_default_registry() -> Any:
        """Create a SARC ConstraintRegistry with default constraints.

        This is a convenience method for users who don't have an
        existing SARC registry.
        """
        if not SARC_AVAILABLE:
            raise ImportError("SARC package not available")

        registry = ConstraintRegistry()

        # Budget constraint (hard, pre-action → HIGH, PRE_EMPTIVE)
        def budget_predicate(context: dict) -> tuple[bool, dict]:
            amount = context.get("_action_params", {}).get("amount", 0)
            return amount <= 500, {"amount": amount, "limit": 500}

        registry.register(ConstraintSpec(
            name="budget_limit",
            description="Per-action budget limit",
            source=ConstraintSource.REGULATORY,
            constraint_class=ConstraintClass.HARD,
            predicate=budget_predicate,
            verification_point=VerificationPoint.PRE_ACTION,
            response_protocol=ResponseProtocol.BLOCK,
        ))

        # Rate limit constraint (soft, action-time → MEDIUM, CONCURRENT)
        def rate_predicate(context: dict) -> tuple[bool, dict]:
            step = context.get("_step", 0)
            return step % 10 != 0, {"step": step}

        registry.register(ConstraintSpec(
            name="rate_limit",
            description="Rate limiting for API calls",
            source=ConstraintSource.OPERATIONAL,
            constraint_class=ConstraintClass.SOFT,
            predicate=rate_predicate,
            verification_point=VerificationPoint.ACTION_TIME,
            response_protocol=ResponseProtocol.THROTTLE,
        ))

        # Audit constraint (soft, post-action → LOW, POST_HOC)
        def audit_predicate(context: dict) -> tuple[bool, dict]:
            return True, {"audited": True}

        registry.register(ConstraintSpec(
            name="data_access_audit",
            description="Audit trail for data access",
            source=ConstraintSource.ORGANIZATIONAL,
            constraint_class=ConstraintClass.SOFT,
            predicate=audit_predicate,
            verification_point=VerificationPoint.POST_ACTION,
            response_protocol=ResponseProtocol.LOG_AND_CONTINUE,
        ))

        return registry
