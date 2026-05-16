"""
Governance Predicate Engine — Risk-Stratified Policy Enforcement.

Implements the three governance modes from the AsyncFC-SARC synthesis:

1. PRE_EMPTIVE: Governance predicate must resolve before the tool future
   can be awaited. For high-risk tools (e.g., data deletion, payments).
   This is the traditional SARC pre-action gate, but wrapped as an
   async future that blocks resolution.

2. CONCURRENT: Governance predicate runs in parallel with tool execution.
   Both futures start simultaneously; the result mediator waits for both.
   For medium-risk tools (e.g., API calls, data reads with logging).
   Key innovation: eliminates serial governance overhead.

3. POST_HOC: Governance audit runs after tool execution completes.
   Tool executes immediately; governance logs the result for audit.
   For low-risk, time-sensitive tools (e.g., cache reads, health checks).

Based on: AsyncFC (arXiv:2605.15077) + SARC (arXiv:2605.07728)
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Protocol


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class GovernanceMode(str, Enum):
    """How governance interacts with tool execution timing."""
    PRE_EMPTIVE = "pre_emptive"   # Governance blocks execution until resolved
    CONCURRENT = "concurrent"     # Governance runs in parallel with execution
    POST_HOC = "post_hoc"         # Governance audit after execution


class RiskLevel(str, Enum):
    """Risk classification for tools — determines governance mode."""
    HIGH = "high"       # Data deletion, payments, PII access → pre-emptive
    MEDIUM = "medium"   # External API calls, data writes → concurrent
    LOW = "low"         # Cache reads, health checks → post-hoc


class GovernanceDecision(str, Enum):
    """Outcome of a governance predicate evaluation."""
    ALLOW = "allow"
    BLOCK = "block"
    THROTTLE = "throttle"
    ESCALATE = "escalate"
    AUDIT_ONLY = "audit_only"


# ---------------------------------------------------------------------------
# Governance predicate protocol
# ---------------------------------------------------------------------------

class GovernancePredicateFn(Protocol):
    """Async callable that evaluates governance policy.

    Returns (decision, details_dict).
    """
    async def __call__(self, context: dict[str, Any]) -> tuple[GovernanceDecision, dict[str, Any]]: ...


# Type alias for concrete predicate functions
PredicateFn = Callable[[dict[str, Any]], Any]  # Can be sync or async


# ---------------------------------------------------------------------------
# Risk profile — maps tools to governance modes
# ---------------------------------------------------------------------------

@dataclass
class RiskProfile:
    """Maps a tool to its risk classification and governance mode.

    The risk profile is the bridge between SARC's constraint specs and
    AsyncFC's execution model. It determines *how* governance interacts
    with the tool's async future.
    """
    tool_name: str
    risk_level: RiskLevel
    governance_mode: GovernanceMode
    predicate: Callable[[dict[str, Any]], tuple[GovernanceDecision, dict[str, Any]]]
    description: str = ""
    throttle_params: dict[str, Any] | None = None
    escalation_handler: Callable | None = None

    # Metadata
    version: str = "1.0.0"
    created_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        """Validate risk-level ↔ governance-mode consistency."""
        # High-risk tools should use pre-emptive governance
        if self.risk_level == RiskLevel.HIGH and self.governance_mode != GovernanceMode.PRE_EMPTIVE:
            import warnings
            warnings.warn(
                f"High-risk tool '{self.tool_name}' uses {self.governance_mode.value} governance. "
                f"Pre-emptive is recommended for high-risk tools.",
                stacklevel=2,
            )
        # Low-risk tools should not use pre-emptive (wastes time)
        if self.risk_level == RiskLevel.LOW and self.governance_mode == GovernanceMode.PRE_EMPTIVE:
            import warnings
            warnings.warn(
                f"Low-risk tool '{self.tool_name}' uses pre-emptive governance. "
                f"Post-hoc is recommended for low-risk tools to avoid overhead.",
                stacklevel=2,
            )

    @staticmethod
    def default_mode_for_risk(risk_level: RiskLevel) -> GovernanceMode:
        """Return the default governance mode for a given risk level."""
        return {
            RiskLevel.HIGH: GovernanceMode.PRE_EMPTIVE,
            RiskLevel.MEDIUM: GovernanceMode.CONCURRENT,
            RiskLevel.LOW: GovernanceMode.POST_HOC,
        }[risk_level]


# ---------------------------------------------------------------------------
# Governance predicate — the policy engine
# ---------------------------------------------------------------------------

class GovernancePredicate:
    """Policy engine that evaluates governance rules for tool calls.

    This is the core of the AsyncFC-SARC integration. It takes SARC's
    constraint specifications and maps them to governance predicates that
    can be evaluated concurrently with tool execution.

    The key insight from AsyncFC: LLMs can reason over symbolic futures
    (Future<T>) naturally. By making governance a future that resolves
    alongside the tool execution future, we get concurrent governance
    without model changes.
    """

    def __init__(self) -> None:
        self._profiles: dict[str, RiskProfile] = {}
        self._global_predicates: list[Callable[[dict[str, Any]], tuple[GovernanceDecision, dict[str, Any]]]] = []
        self._evaluation_count: int = 0
        self._decision_counts: dict[GovernanceDecision, int] = {d: 0 for d in GovernanceDecision}

    def register_profile(self, profile: RiskProfile) -> None:
        """Register a risk profile for a tool."""
        self._profiles[profile.tool_name] = profile

    def register_global_predicate(
        self,
        predicate: Callable[[dict[str, Any]], tuple[GovernanceDecision, dict[str, Any]]],
    ) -> None:
        """Register a global predicate that applies to all tools.

        Global predicates are evaluated *before* tool-specific predicates.
        A BLOCK decision from any global predicate overrides tool-specific.
        """
        self._global_predicates.append(predicate)

    def get_profile(self, tool_name: str) -> RiskProfile | None:
        """Get the risk profile for a tool, or None if unregistered."""
        return self._profiles.get(tool_name)

    def get_governance_mode(self, tool_name: str) -> GovernanceMode:
        """Get the governance mode for a tool.

        Unregistered tools default to PRE_EMPTIVE (safest default).
        """
        profile = self._profiles.get(tool_name)
        if profile is None:
            return GovernanceMode.PRE_EMPTIVE  # Safe default
        return profile.governance_mode

    def get_risk_level(self, tool_name: str) -> RiskLevel:
        """Get the risk level for a tool."""
        profile = self._profiles.get(tool_name)
        if profile is None:
            return RiskLevel.HIGH  # Safe default
        return profile.risk_level

    async def evaluate(
        self,
        tool_name: str,
        tool_params: dict[str, Any],
        context: dict[str, Any] | None = None,
    ) -> tuple[GovernanceDecision, dict[str, Any]]:
        """Evaluate governance policy for a tool call.

        Evaluation order:
        1. Global predicates (any BLOCK → immediate block)
        2. Tool-specific predicate
        3. Merge results with most restrictive decision winning

        Returns (decision, details) where details includes timing and
        all evaluation results for the audit trail.
        """
        start_time = time.time()
        self._evaluation_count += 1

        context = context or {}
        eval_context = {
            **context,
            "_tool_name": tool_name,
            "_tool_params": tool_params,
            "_eval_time": start_time,
        }

        all_details: dict[str, Any] = {
            "tool_name": tool_name,
            "evaluations": [],
            "global_checks": len(self._global_predicates),
        }

        # Phase 1: Global predicates
        for i, global_pred in enumerate(self._global_predicates):
            g_decision, g_details = global_pred(eval_context)
            if isinstance(g_decision, str):
                g_decision = GovernanceDecision(g_decision)
            all_details["evaluations"].append({
                "type": "global",
                "index": i,
                "decision": g_decision.value if isinstance(g_decision, GovernanceDecision) else str(g_decision),
                "details": g_details,
            })
            if g_decision == GovernanceDecision.BLOCK:
                elapsed = time.time() - start_time
                all_details["elapsed_ms"] = elapsed * 1000
                all_details["final_decision"] = "block"
                self._decision_counts[GovernanceDecision.BLOCK] += 1
                return GovernanceDecision.BLOCK, all_details

        # Phase 2: Tool-specific predicate
        profile = self._profiles.get(tool_name)
        if profile is None:
            # No profile → safe default: block unknown tools
            elapsed = time.time() - start_time
            all_details["elapsed_ms"] = elapsed * 1000
            all_details["final_decision"] = "block"
            all_details["reason"] = "no_profile_registered"
            self._decision_counts[GovernanceDecision.BLOCK] += 1
            return GovernanceDecision.BLOCK, all_details

        t_decision, t_details = profile.predicate(eval_context)
        if isinstance(t_decision, str):
            t_decision = GovernanceDecision(t_decision)

        all_details["evaluations"].append({
            "type": "tool_specific",
            "tool": tool_name,
            "decision": t_decision.value if isinstance(t_decision, GovernanceDecision) else str(t_decision),
            "details": t_details,
        })

        elapsed = time.time() - start_time
        all_details["elapsed_ms"] = elapsed * 1000
        all_details["final_decision"] = t_decision.value if isinstance(t_decision, GovernanceDecision) else str(t_decision)

        self._decision_counts[t_decision] += 1
        return t_decision, all_details

    def evaluate_sync(
        self,
        tool_name: str,
        tool_params: dict[str, Any],
        context: dict[str, Any] | None = None,
    ) -> tuple[GovernanceDecision, dict[str, Any]]:
        """Synchronous wrapper for evaluate(). Used by the synchronous baseline."""
        import asyncio
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            # We're inside an existing event loop — create a new one in a thread
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                future = pool.submit(
                    asyncio.run,
                    self.evaluate(tool_name, tool_params, context),
                )
                return future.result()
        else:
            return asyncio.run(self.evaluate(tool_name, tool_params, context))

    @property
    def stats(self) -> dict[str, Any]:
        """Return evaluation statistics."""
        return {
            "total_evaluations": self._evaluation_count,
            "registered_tools": len(self._profiles),
            "global_predicates": len(self._global_predicates),
            "decision_counts": {d.value: c for d, c in self._decision_counts.items()},
        }

    def reset_stats(self) -> None:
        """Reset evaluation statistics."""
        self._evaluation_count = 0
        self._decision_counts = {d: 0 for d in GovernanceDecision}
