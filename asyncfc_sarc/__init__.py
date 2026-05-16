"""
AsyncFC-SARC — Governed Asynchronous Tool Execution

Integrates AsyncFC's future-based async function calling (arXiv:2605.15077)
with SARC runtime governance (arXiv:2605.07728) to create "governed futures" —
async tool executions where governance verification happens concurrently with
tool execution, eliminating the serial governance bottleneck.

Key innovation: risk-stratified governance modes
  - Pre-emptive: governance blocks future resolution (high-risk tools)
  - Concurrent: governance runs in parallel with execution (medium-risk)
  - Post-hoc: governance audit after completion (low-risk tools)

Based on:
  - AsyncFC: arXiv:2605.15077 (Feng et al., 2026)
  - SARC: arXiv:2605.07728 (Governance-by-Architecture for Agentic AI)
"""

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
from .governed_future import GovernedFuture, GovernedFutureOrchestrator
from .sarc_integration import SARCPolicyBridge

__version__ = "0.1.0"

__all__ = [
    # Governance
    "GovernanceDecision",
    "GovernanceMode",
    "GovernancePredicate",
    "RiskLevel",
    "RiskProfile",
    # Execution
    "AsyncExecutor",
    "ToolCall",
    "ToolResult",
    # Result
    "GovernedResult",
    "ResultMediator",
    # Audit
    "AuditEntry",
    "AuditTrail",
    # Core
    "GovernedFuture",
    "GovernedFutureOrchestrator",
    # SARC bridge
    "SARCPolicyBridge",
]
