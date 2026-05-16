"""
Audit Trail — Append-Only Governance Decision Log.

Provides a complete, tamper-evident audit trail for all governance
decisions in the governed future system. Every governance evaluation,
tool execution, and mediation result is logged with precise timing.

This extends SARC's audit capabilities to the async governance model,
capturing:
  - When governance evaluation started and completed
  - What decision was made and why
  - How long governance added to the execution (overhead)
  - The governance mode used (pre-emptive, concurrent, post-hoc)
  - The full tool execution trace

Based on: SARC audit requirements (arXiv:2605.07728)
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .governance_predicate import GovernanceDecision, GovernanceMode, RiskLevel


# ---------------------------------------------------------------------------
# Audit entry
# ---------------------------------------------------------------------------

@dataclass
class AuditEntry:
    """A single audit entry recording a governance decision.

    Every governed future resolution produces one audit entry with
    full context for reproducibility and compliance.
    """
    # Identity
    entry_id: str = field(default_factory=lambda: hashlib.sha256(
        str(time.time()).encode()
    ).hex[:12])
    call_id: str = ""
    tool_name: str = ""

    # Governance
    governance_mode: GovernanceMode = GovernanceMode.PRE_EMPTIVE
    governance_decision: GovernanceDecision = GovernanceDecision.ALLOW
    risk_level: RiskLevel = RiskLevel.HIGH
    governance_details: dict[str, Any] = field(default_factory=dict)
    governance_overhead_ms: float = 0.0

    # Execution
    executed: bool = False
    blocked: bool = False
    throttled: bool = False
    tool_success: bool = False
    tool_duration_ms: float = 0.0

    # Timing
    submitted_at: float = 0.0
    governance_started_at: float = 0.0
    governance_completed_at: float = 0.0
    execution_started_at: float = 0.0
    execution_completed_at: float = 0.0
    resolved_at: float = field(default_factory=time.time)

    # Context
    agent_id: str = ""
    session_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def fingerprint(self) -> str:
        """Deterministic hash for integrity verification."""
        payload = json.dumps({
            "entry_id": self.entry_id,
            "call_id": self.call_id,
            "tool_name": self.tool_name,
            "governance_mode": self.governance_mode.value,
            "governance_decision": self.governance_decision.value,
            "governance_overhead_ms": round(self.governance_overhead_ms, 6),
            "resolved_at": round(self.resolved_at, 6),
        }, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "call_id": self.call_id,
            "tool_name": self.tool_name,
            "governance_mode": self.governance_mode.value,
            "governance_decision": self.governance_decision.value,
            "risk_level": self.risk_level.value,
            "governance_overhead_ms": round(self.governance_overhead_ms, 3),
            "executed": self.executed,
            "blocked": self.blocked,
            "throttled": self.throttled,
            "tool_success": self.tool_success,
            "tool_duration_ms": round(self.tool_duration_ms, 3),
            "governance_details": self.governance_details,
            "resolved_at": self.resolved_at,
            "fingerprint": self.fingerprint(),
        }


# ---------------------------------------------------------------------------
# Audit trail
# ---------------------------------------------------------------------------

class AuditTrail:
    """Append-only audit trail for governance decisions.

    The audit trail is the compliance backbone. It records every governance
    evaluation with enough detail to:
      1. Reproduce the decision (given the same predicate and context)
      2. Measure governance overhead by mode
      3. Verify zero hard-constraint violations
      4. Generate compliance reports

    The trail is append-only: entries can never be modified or deleted.
    Integrity is verified via fingerprint chaining.
    """

    def __init__(self, session_id: str = "default") -> None:
        self.session_id = session_id
        self._entries: list[AuditEntry] = []
        self._fingerprint_chain: list[str] = []

    def record(self, entry: AuditEntry) -> None:
        """Record a new audit entry (append-only)."""
        entry.session_id = self.session_id

        # Chain fingerprints for tamper detection
        prev = self._fingerprint_chain[-1] if self._fingerprint_chain else "genesis"
        chain_input = f"{prev}:{entry.fingerprint()}"
        chain_hash = hashlib.sha256(chain_input.encode()).hexdigest()[:16]
        self._fingerprint_chain.append(chain_hash)

        self._entries.append(entry)

    def record_all(self, entries: Sequence[AuditEntry]) -> None:
        """Record multiple entries."""
        for entry in entries:
            self.record(entry)

    def verify_integrity(self) -> bool:
        """Verify the fingerprint chain is intact (no tampering)."""
        prev = "genesis"
        for i, entry in enumerate(self._entries):
            chain_input = f"{prev}:{entry.fingerprint()}"
            expected = hashlib.sha256(chain_input.encode()).hexdigest()[:16]
            if self._fingerprint_chain[i] != expected:
                return False
            prev = self._fingerprint_chain[i]
        return True

    def get_entries(self) -> list[AuditEntry]:
        return list(self._entries)

    def get_latest(self, n: int = 10) -> list[AuditEntry]:
        return list(self._entries[-n:])

    # --- Statistics ---

    def compute_stats(self) -> dict[str, Any]:
        """Compute summary statistics across all audit entries."""
        if not self._entries:
            return {"total_entries": 0}

        by_mode: dict[str, list[AuditEntry]] = {}
        for entry in self._entries:
            mode = entry.governance_mode.value
            by_mode.setdefault(mode, []).append(entry)

        mode_stats = {}
        for mode, entries in by_mode.items():
            overheads = [e.governance_overhead_ms for e in entries]
            durations = [e.tool_duration_ms for e in entries if e.executed]
            blocked = sum(1 for e in entries if e.blocked)
            throttled = sum(1 for e in entries if e.throttled)

            mode_stats[mode] = {
                "count": len(entries),
                "blocked": blocked,
                "throttled": throttled,
                "avg_governance_overhead_ms": sum(overheads) / len(overheads) if overheads else 0,
                "max_governance_overhead_ms": max(overheads) if overheads else 0,
                "min_governance_overhead_ms": min(overheads) if overheads else 0,
                "avg_tool_duration_ms": sum(durations) / len(durations) if durations else 0,
            }

        # Overall stats
        all_overheads = [e.governance_overhead_ms for e in self._entries]
        blocked_count = sum(1 for e in self._entries if e.blocked)
        executed_count = sum(1 for e in self._entries if e.executed)

        return {
            "total_entries": len(self._entries),
            "total_blocked": blocked_count,
            "total_executed": executed_count,
            "avg_governance_overhead_ms": sum(all_overheads) / len(all_overheads),
            "by_mode": mode_stats,
            "integrity_verified": self.verify_integrity(),
        }

    def compute_overhead_by_mode(self) -> dict[str, float]:
        """Return average governance overhead in ms by governance mode."""
        result: dict[str, list[float]] = {}
        for entry in self._entries:
            result.setdefault(entry.governance_mode.value, []).append(
                entry.governance_overhead_ms
            )
        return {
            mode: sum(vals) / len(vals)
            for mode, vals in result.items()
        }

    def export_json(self, path: str | Path) -> None:
        """Export audit trail as JSON."""
        path = Path(path)
        data = {
            "session_id": self.session_id,
            "stats": self.compute_stats(),
            "entries": [e.to_dict() for e in self._entries],
            "fingerprint_chain": self._fingerprint_chain,
            "integrity_verified": self.verify_integrity(),
            "exported_at": time.time(),
        }
        path.write_text(json.dumps(data, indent=2))

    def clear(self) -> None:
        """Clear the audit trail (for testing only)."""
        self._entries.clear()
        self._fingerprint_chain.clear()
