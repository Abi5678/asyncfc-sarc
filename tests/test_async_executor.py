"""
Tests for AsyncExecutor — AsyncFC-style future-based execution.
"""

import asyncio
import time
import pytest

from asyncfc_sarc.async_executor import AsyncExecutor, ToolCall, ToolResult, ToolRegistry


# ---------------------------------------------------------------------------
# Helper async tools
# ---------------------------------------------------------------------------

async def async_add(a: int, b: int) -> int:
    """Async add with small delay."""
    await asyncio.sleep(0.01)
    return a + b


async def async_slow(delay: float = 0.1) -> str:
    """Async tool with configurable delay."""
    await asyncio.sleep(delay)
    return "done"


async def async_fail(msg: str = "error") -> str:
    """Async tool that always fails."""
    raise ValueError(msg)


def sync_multiply(a: int, b: int) -> int:
    """Sync tool."""
    return a * b


# ---------------------------------------------------------------------------
# Tests: ToolRegistry
# ---------------------------------------------------------------------------

class TestToolRegistry:
    def test_register_and_get(self):
        reg = ToolRegistry()
        reg.register("add", async_add)
        assert reg.get("add") is async_add
        assert reg.get("unknown") is None

    def test_list_tools(self):
        reg = ToolRegistry()
        reg.register("add", async_add)
        reg.register("mul", sync_multiply)
        assert sorted(reg.list_tools()) == ["add", "mul"]

    def test_contains(self):
        reg = ToolRegistry()
        reg.register("add", async_add)
        assert "add" in reg
        assert "unknown" not in reg


# ---------------------------------------------------------------------------
# Tests: AsyncExecutor
# ---------------------------------------------------------------------------

class TestAsyncExecutor:
    @pytest.mark.asyncio
    async def test_submit_and_await(self):
        executor = AsyncExecutor()
        executor.registry.register("add", async_add)

        call = ToolCall(tool_name="add", params={"a": 2, "b": 3})
        future = await executor.submit(call)
        result = await future

        assert result.success
        assert result.result == 5
        assert result.tool_name == "add"

    @pytest.mark.asyncio
    async def test_submit_unknown_tool(self):
        executor = AsyncExecutor()
        call = ToolCall(tool_name="unknown", params={})
        future = await executor.submit(call)
        result = await future

        assert not result.success
        assert "Unknown tool" in result.error

    @pytest.mark.asyncio
    async def test_submit_failing_tool(self):
        executor = AsyncExecutor()
        executor.registry.register("fail", async_fail)

        call = ToolCall(tool_name="fail", params={"msg": "test_error"})
        future = await executor.submit(call)
        result = await future

        assert not result.success
        assert "test_error" in result.error

    @pytest.mark.asyncio
    async def test_submit_sync_tool(self):
        executor = AsyncExecutor()
        executor.registry.register("mul", sync_multiply)

        call = ToolCall(tool_name="mul", params={"a": 3, "b": 4})
        future = await executor.submit(call)
        result = await future

        assert result.success
        assert result.result == 12

    @pytest.mark.asyncio
    async def test_concurrent_submissions(self):
        executor = AsyncExecutor()
        executor.registry.register("slow", async_slow)

        calls = [ToolCall(tool_name="slow", params={"delay": 0.05}) for _ in range(5)]
        futures = await executor.submit_many(calls)

        start = time.time()
        results = await asyncio.gather(*futures)
        elapsed = time.time() - start

        # All should succeed
        assert all(r.success for r in results)
        # Should be concurrent (5 x 50ms = 250ms serial, but ~50-100ms concurrent)
        assert elapsed < 0.25  # Allow some overhead

    @pytest.mark.asyncio
    async def test_result_timing(self):
        executor = AsyncExecutor()
        executor.registry.register("slow", async_slow)

        call = ToolCall(tool_name="slow", params={"delay": 0.05})
        future = await executor.submit(call)
        result = await future

        assert result.duration_ms >= 40  # At least ~50ms
        assert result.started_at > 0
        assert result.completed_at > result.started_at

    @pytest.mark.asyncio
    async def test_stats(self):
        executor = AsyncExecutor()
        executor.registry.register("add", async_add)

        call = ToolCall(tool_name="add", params={"a": 1, "b": 2})
        await executor.submit(call)
        # Let it complete
        await asyncio.sleep(0.05)

        stats = executor.stats
        assert stats["total_calls"] == 1
        assert stats["tools_registered"] == 1
