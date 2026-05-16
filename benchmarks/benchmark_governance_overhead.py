#!/usr/bin/env python3
"""
Benchmark: Governed-Async vs Governed-Sync Latency Comparison.

This benchmark demonstrates the key benefit of the AsyncFC-SARC approach:
concurrent governance verification eliminates the serial governance bottleneck
for medium-risk tools, while maintaining full governance for high-risk tools.

Benchmark design:
  1. Governed-Sync (baseline): governance → tool → result (serial)
  2. Governed-Async (proposed): governance || tool → mediated result (concurrent)

We measure:
  - Total latency per call
  - Governance overhead (time governance adds beyond tool execution)
  - Throughput (calls/second)

Expected results:
  - PRE_EMPTIVE mode: same latency as sync (governance must block)
  - CONCURRENT mode: ~80%+ reduction in governance overhead vs sync
  - POST_HOC mode: ~95%+ reduction (near-zero governance overhead)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from dataclasses import dataclass, field
from typing import Any

# Add parent to path for direct execution
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from asyncfc_sarc.governance_predicate import (
    GovernanceDecision,
    GovernanceMode,
    GovernancePredicate,
    RiskLevel,
    RiskProfile,
)
from asyncfc_sarc.async_executor import AsyncExecutor, ToolCall, ToolRegistry
from asyncfc_sarc.result_mediator import ResultMediator
from asyncfc_sarc.audit_trail import AuditTrail
from asyncfc_sarc.governed_future import GovernedFutureOrchestrator


# ---------------------------------------------------------------------------
# Simulated tools with realistic latencies
# ---------------------------------------------------------------------------

async def tool_fast_read(key: str = "x") -> dict:
    """Simulated cache read: 5ms."""
    await asyncio.sleep(0.005)
    return {"key": key, "value": "cached_data"}


async def tool_api_call(endpoint: str = "/api", data: dict = None) -> dict:
    """Simulated API call: 50ms."""
    await asyncio.sleep(0.05)
    return {"endpoint": endpoint, "status": 200}


async def tool_db_write(table: str = "users", data: dict = None) -> dict:
    """Simulated DB write: 30ms."""
    await asyncio.sleep(0.03)
    return {"table": table, "rows_affected": 1}


async def tool_payment(amount: float = 0, recipient: str = "") -> dict:
    """Simulated payment: 40ms."""
    await asyncio.sleep(0.04)
    return {"payment_id": "pay-123", "amount": amount}


# ---------------------------------------------------------------------------
# Governance predicates with configurable evaluation time
# ---------------------------------------------------------------------------

def make_predicate_with_delay(
    decision: GovernanceDecision = GovernanceDecision.ALLOW,
    delay_ms: float = 20.0,
):
    """Create a governance predicate with a fixed evaluation delay."""
    def predicate(context: dict) -> tuple[GovernanceDecision, dict]:
        time.sleep(delay_ms / 1000)  # Simulate governance evaluation time
        return decision, {"eval_delay_ms": delay_ms}
    return predicate


# ---------------------------------------------------------------------------
# Benchmark configuration
# ---------------------------------------------------------------------------

@dataclass
class BenchmarkConfig:
    n_calls: int = 50
    governance_delay_ms: float = 20.0
    warmup_calls: int = 5
    tool_delay_ms: float = 50.0


@dataclass
class BenchmarkResult:
    mode: str
    n_calls: int
    total_time_ms: float
    avg_latency_ms: float
    median_latency_ms: float
    p95_latency_ms: float
    avg_governance_overhead_ms: float
    governance_overhead_reduction_pct: float = 0.0
    throughput_calls_per_sec: float = 0.0


# ---------------------------------------------------------------------------
# Benchmark runners
# ---------------------------------------------------------------------------

async def run_sync_baseline(config: BenchmarkConfig) -> BenchmarkResult:
    """Run governed-sync baseline: governance THEN execution (serial)."""
    orch = GovernedFutureOrchestrator()
    orch.register_tool("api_call", tool_api_call)
    orch.register_risk_profile(RiskProfile(
        tool_name="api_call",
        risk_level=RiskLevel.MEDIUM,
        governance_mode=GovernanceMode.PRE_EMPTIVE,  # Forces serial
        predicate=make_predicate_with_delay(
            GovernanceDecision.ALLOW, config.governance_delay_ms
        ),
    ))

    # Warmup
    for _ in range(config.warmup_calls):
        await orch.submit_and_resolve("api_call", {"endpoint": "/warmup"})

    # Actual benchmark
    latencies = []
    start = time.time()

    for _ in range(config.n_calls):
        call_start = time.time()
        result = await orch.submit_and_resolve("api_call", {"endpoint": "/bench"})
        call_end = time.time()
        latencies.append((call_end - call_start) * 1000)

    total_time = time.time() - start

    trail = orch.get_audit_trail()
    stats = trail.compute_stats()
    avg_overhead = stats.get("by_mode", {}).get("pre_emptive", {}).get(
        "avg_governance_overhead_ms", 0
    )

    latencies.sort()
    return BenchmarkResult(
        mode="governed_sync",
        n_calls=config.n_calls,
        total_time_ms=total_time * 1000,
        avg_latency_ms=statistics.mean(latencies),
        median_latency_ms=statistics.median(latencies),
        p95_latency_ms=latencies[int(len(latencies) * 0.95)],
        avg_governance_overhead_ms=avg_overhead,
        throughput_calls_per_sec=config.n_calls / total_time,
    )


async def run_concurrent_governed(config: BenchmarkConfig) -> BenchmarkResult:
    """Run governed-async with CONCURRENT mode: governance || execution."""
    orch = GovernedFutureOrchestrator()
    orch.register_tool("api_call", tool_api_call)
    orch.register_risk_profile(RiskProfile(
        tool_name="api_call",
        risk_level=RiskLevel.MEDIUM,
        governance_mode=GovernanceMode.CONCURRENT,
        predicate=make_predicate_with_delay(
            GovernanceDecision.ALLOW, config.governance_delay_ms
        ),
    ))

    # Warmup
    for _ in range(config.warmup_calls):
        await orch.submit_and_resolve("api_call", {"endpoint": "/warmup"})

    # Actual benchmark
    latencies = []
    start = time.time()

    for _ in range(config.n_calls):
        call_start = time.time()
        result = await orch.submit_and_resolve("api_call", {"endpoint": "/bench"})
        call_end = time.time()
        latencies.append((call_end - call_start) * 1000)

    total_time = time.time() - start

    trail = orch.get_audit_trail()
    stats = trail.compute_stats()
    avg_overhead = stats.get("by_mode", {}).get("concurrent", {}).get(
        "avg_governance_overhead_ms", 0
    )

    latencies.sort()
    return BenchmarkResult(
        mode="governed_async_concurrent",
        n_calls=config.n_calls,
        total_time_ms=total_time * 1000,
        avg_latency_ms=statistics.mean(latencies),
        median_latency_ms=statistics.median(latencies),
        p95_latency_ms=latencies[int(len(latencies) * 0.95)],
        avg_governance_overhead_ms=avg_overhead,
        throughput_calls_per_sec=config.n_calls / total_time,
    )


async def run_post_hoc_governed(config: BenchmarkConfig) -> BenchmarkResult:
    """Run governed-async with POST_HOC mode: execution then audit."""
    orch = GovernedFutureOrchestrator()
    orch.register_tool("api_call", tool_api_call)
    orch.register_risk_profile(RiskProfile(
        tool_name="api_call",
        risk_level=RiskLevel.LOW,
        governance_mode=GovernanceMode.POST_HOC,
        predicate=make_predicate_with_delay(
            GovernanceDecision.ALLOW, config.governance_delay_ms
        ),
    ))

    # Warmup
    for _ in range(config.warmup_calls):
        await orch.submit_and_resolve("api_call", {"endpoint": "/warmup"})

    # Actual benchmark
    latencies = []
    start = time.time()

    for _ in range(config.n_calls):
        call_start = time.time()
        result = await orch.submit_and_resolve("api_call", {"endpoint": "/bench"})
        call_end = time.time()
        latencies.append((call_end - call_start) * 1000)

    total_time = time.time() - start

    trail = orch.get_audit_trail()
    stats = trail.compute_stats()
    avg_overhead = stats.get("by_mode", {}).get("post_hoc", {}).get(
        "avg_governance_overhead_ms", 0
    )

    latencies.sort()
    return BenchmarkResult(
        mode="governed_async_post_hoc",
        n_calls=config.n_calls,
        total_time_ms=total_time * 1000,
        avg_latency_ms=statistics.mean(latencies),
        median_latency_ms=statistics.median(latencies),
        p95_latency_ms=latencies[int(len(latencies) * 0.95)],
        avg_governance_overhead_ms=avg_overhead,
        throughput_calls_per_sec=config.n_calls / total_time,
    )


# ---------------------------------------------------------------------------
# Main benchmark
# ---------------------------------------------------------------------------

async def run_benchmark(config: BenchmarkConfig) -> dict[str, Any]:
    """Run all benchmarks and compute comparisons."""
    print(f"Running benchmark: {config.n_calls} calls, "
          f"governance delay={config.governance_delay_ms}ms")
    print(f"  Tool delay={config.tool_delay_ms}ms")
    print()

    results = {}

    # Sync baseline
    print("  Running governed-sync baseline...")
    sync_result = await run_sync_baseline(config)
    results["sync"] = sync_result

    # Concurrent governed
    print("  Running governed-async (concurrent)...")
    concurrent_result = await run_concurrent_governed(config)
    results["concurrent"] = concurrent_result

    # Post-hoc governed
    print("  Running governed-async (post-hoc)...")
    post_hoc_result = await run_post_hoc_governed(config)
    results["post_hoc"] = post_hoc_result

    # Compute overhead reductions
    sync_overhead = sync_result.avg_governance_overhead_ms
    if sync_overhead > 0:
        concurrent_result.governance_overhead_reduction_pct = (
            (sync_overhead - concurrent_result.avg_governance_overhead_ms) / sync_overhead * 100
        )
        post_hoc_result.governance_overhead_reduction_pct = (
            (sync_overhead - post_hoc_result.avg_governance_overhead_ms) / sync_overhead * 100
        )

    # Print results
    print()
    print("=" * 70)
    print("BENCHMARK RESULTS")
    print("=" * 70)
    print(f"{'Metric':<35} {'Sync':>10} {'Concurrent':>12} {'Post-hoc':>12}")
    print("-" * 70)
    print(f"{'Avg latency (ms)':<35} {sync_result.avg_latency_ms:>10.1f} "
          f"{concurrent_result.avg_latency_ms:>12.1f} {post_hoc_result.avg_latency_ms:>12.1f}")
    print(f"{'Median latency (ms)':<35} {sync_result.median_latency_ms:>10.1f} "
          f"{concurrent_result.median_latency_ms:>12.1f} {post_hoc_result.median_latency_ms:>12.1f}")
    print(f"{'P95 latency (ms)':<35} {sync_result.p95_latency_ms:>10.1f} "
          f"{concurrent_result.p95_latency_ms:>12.1f} {post_hoc_result.p95_latency_ms:>12.1f}")
    print(f"{'Avg governance overhead (ms)':<35} {sync_result.avg_governance_overhead_ms:>10.1f} "
          f"{concurrent_result.avg_governance_overhead_ms:>12.1f} {post_hoc_result.avg_governance_overhead_ms:>12.1f}")
    print(f"{'Governance overhead reduction (%)':<35} {'baseline':>10} "
          f"{concurrent_result.governance_overhead_reduction_pct:>11.1f}% "
          f"{post_hoc_result.governance_overhead_reduction_pct:>11.1f}%")
    print(f"{'Throughput (calls/sec)':<35} {sync_result.throughput_calls_per_sec:>10.1f} "
          f"{concurrent_result.throughput_calls_per_sec:>12.1f} {post_hoc_result.throughput_calls_per_sec:>12.1f}")
    print("=" * 70)

    return {
        "config": {
            "n_calls": config.n_calls,
            "governance_delay_ms": config.governance_delay_ms,
            "tool_delay_ms": config.tool_delay_ms,
        },
        "sync": {
            "avg_latency_ms": sync_result.avg_latency_ms,
            "median_latency_ms": sync_result.median_latency_ms,
            "p95_latency_ms": sync_result.p95_latency_ms,
            "avg_governance_overhead_ms": sync_result.avg_governance_overhead_ms,
            "throughput_calls_per_sec": sync_result.throughput_calls_per_sec,
        },
        "concurrent": {
            "avg_latency_ms": concurrent_result.avg_latency_ms,
            "median_latency_ms": concurrent_result.median_latency_ms,
            "p95_latency_ms": concurrent_result.p95_latency_ms,
            "avg_governance_overhead_ms": concurrent_result.avg_governance_overhead_ms,
            "governance_overhead_reduction_pct": concurrent_result.governance_overhead_reduction_pct,
            "throughput_calls_per_sec": concurrent_result.throughput_calls_per_sec,
        },
        "post_hoc": {
            "avg_latency_ms": post_hoc_result.avg_latency_ms,
            "median_latency_ms": post_hoc_result.median_latency_ms,
            "p95_latency_ms": post_hoc_result.p95_latency_ms,
            "avg_governance_overhead_ms": post_hoc_result.avg_governance_overhead_ms,
            "governance_overhead_reduction_pct": post_hoc_result.governance_overhead_reduction_pct,
            "throughput_calls_per_sec": post_hoc_result.throughput_calls_per_sec,
        },
    }


def main():
    parser = argparse.ArgumentParser(description="AsyncFC-SARC Governance Overhead Benchmark")
    parser.add_argument("--n-calls", type=int, default=50, help="Number of calls per mode")
    parser.add_argument("--governance-delay", type=float, default=20.0, help="Governance eval delay (ms)")
    parser.add_argument("--tool-delay", type=float, default=50.0, help="Tool execution delay (ms)")
    parser.add_argument("--output", type=str, default=None, help="Output JSON path")
    args = parser.parse_args()

    config = BenchmarkConfig(
        n_calls=args.n_calls,
        governance_delay_ms=args.governance_delay,
        tool_delay_ms=args.tool_delay,
    )

    results = asyncio.run(run_benchmark(config))

    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
