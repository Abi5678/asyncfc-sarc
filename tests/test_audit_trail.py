"""
Tests for AuditTrail — Append-only governance decision log.
"""

import json
import tempfile
import time
import pytest

from asyncfc_sarc.audit_trail import AuditEntry, AuditTrail
from asyncfc_sarc.governance_predicate import GovernanceDecision, GovernanceMode, RiskLevel


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_entry(
    tool_name: str = "test_tool",
    governance_mode: GovernanceMode = GovernanceMode.CONCURRENT,
    governance_decision: GovernanceDecision = GovernanceDecision.ALLOW,
    overhead_ms: float = 5.0,
    risk_level: RiskLevel = RiskLevel.MEDIUM,
) -> AuditEntry:
    return AuditEntry(
        call_id="call-001",
        tool_name=tool_name,
        governance_mode=governance_mode,
        governance_decision=governance_decision,
        risk_level=risk_level,
        governance_overhead_ms=overhead_ms,
        executed=True,
        blocked=False,
    )


# ---------------------------------------------------------------------------
# Tests: AuditEntry
# ---------------------------------------------------------------------------

class TestAuditEntry:
    def test_fingerprint_deterministic(self):
        entry = make_entry()
        fp1 = entry.fingerprint()
        fp2 = entry.fingerprint()
        assert fp1 == fp2
        assert len(fp1) == 16

    def test_to_dict(self):
        entry = make_entry()
        d = entry.to_dict()
        assert d["governance_mode"] == "concurrent"
        assert d["governance_decision"] == "allow"
        assert "fingerprint" in d


# ---------------------------------------------------------------------------
# Tests: AuditTrail
# ---------------------------------------------------------------------------

class TestAuditTrail:
    def test_record_and_get(self):
        trail = AuditTrail(session_id="test-session")
        entry = make_entry()
        trail.record(entry)

        entries = trail.get_entries()
        assert len(entries) == 1
        assert entries[0].call_id == "call-001"

    def test_record_all(self):
        trail = AuditTrail()
        entries = [make_entry(tool_name=f"tool_{i}") for i in range(5)]
        trail.record_all(entries)
        assert len(trail.get_entries()) == 5

    def test_integrity_verification(self):
        trail = AuditTrail()
        trail.record(make_entry())
        trail.record(make_entry())
        trail.record(make_entry())
        assert trail.verify_integrity()

    def test_compute_stats(self):
        trail = AuditTrail()

        # Pre-emptive entries (higher overhead)
        for _ in range(5):
            trail.record(AuditEntry(
                call_id="call-1",
                tool_name="delete_user",
                governance_mode=GovernanceMode.PRE_EMPTIVE,
                governance_decision=GovernanceDecision.BLOCK,
                risk_level=RiskLevel.HIGH,
                governance_overhead_ms=50.0,
                blocked=True,
            ))

        # Concurrent entries (lower overhead)
        for _ in range(5):
            trail.record(AuditEntry(
                call_id="call-2",
                tool_name="api_call",
                governance_mode=GovernanceMode.CONCURRENT,
                governance_decision=GovernanceDecision.ALLOW,
                risk_level=RiskLevel.MEDIUM,
                governance_overhead_ms=2.0,
                executed=True,
            ))

        # Post-hoc entries (near-zero overhead)
        for _ in range(5):
            trail.record(AuditEntry(
                call_id="call-3",
                tool_name="health_check",
                governance_mode=GovernanceMode.POST_HOC,
                governance_decision=GovernanceDecision.AUDIT_ONLY,
                risk_level=RiskLevel.LOW,
                governance_overhead_ms=0.5,
                executed=True,
            ))

        stats = trail.compute_stats()
        assert stats["total_entries"] == 15
        assert stats["total_blocked"] == 5
        assert stats["total_executed"] == 10

        # Overhead by mode
        by_mode = stats["by_mode"]
        assert by_mode["pre_emptive"]["avg_governance_overhead_ms"] == 50.0
        assert by_mode["concurrent"]["avg_governance_overhead_ms"] == 2.0
        assert by_mode["post_hoc"]["avg_governance_overhead_ms"] == 0.5

    def test_compute_overhead_by_mode(self):
        trail = AuditTrail()
        trail.record(AuditEntry(
            call_id="c1", tool_name="t1",
            governance_mode=GovernanceMode.PRE_EMPTIVE,
            governance_decision=GovernanceDecision.ALLOW,
            governance_overhead_ms=100.0,
            executed=True,
        ))
        trail.record(AuditEntry(
            call_id="c2", tool_name="t2",
            governance_mode=GovernanceMode.CONCURRENT,
            governance_decision=GovernanceDecision.ALLOW,
            governance_overhead_ms=5.0,
            executed=True,
        ))

        overheads = trail.compute_overhead_by_mode()
        assert overheads["pre_emptive"] == 100.0
        assert overheads["concurrent"] == 5.0

    def test_export_json(self):
        trail = AuditTrail(session_id="export-test")
        trail.record(make_entry())

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
            path = f.name

        trail.export_json(path)

        with open(path) as f:
            data = json.load(f)

        assert data["session_id"] == "export-test"
        assert len(data["entries"]) == 1
        assert data["integrity_verified"] is True

    def test_get_latest(self):
        trail = AuditTrail()
        for i in range(20):
            trail.record(make_entry(tool_name=f"tool_{i}"))

        latest = trail.get_latest(n=5)
        assert len(latest) == 5
        assert latest[-1].tool_name == "tool_19"

    def test_clear(self):
        trail = AuditTrail()
        trail.record(make_entry())
        trail.clear()
        assert len(trail.get_entries()) == 0
