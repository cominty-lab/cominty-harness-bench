"""run_task()'s idle-stream watchdog, exercised against fakes -- cominty_sdk is
installed in this environment, so these import bench.client directly (unlike
bench.runner's fakes layer, which keeps the SDK import lazy/optional)."""
import asyncio
from types import SimpleNamespace

import pytest
from cominty_sdk import MessageStatus

from bench.client import run_task


class _NeverEndingRun:
    """A stream that never yields another event -- simulates the observed gap
    where the server finishes but the live stream never signals it."""

    def __init__(self, thread_id="t1", message_id="m1"):
        self.thread = SimpleNamespace(id=thread_id)
        self.message_id = message_id

    def __aiter__(self):
        return self

    async def __anext__(self):
        await asyncio.sleep(3600)  # the test's short timeout_s fires long before this


def _fake_client(run, resolved_message=None, get_thread_raises=False):
    async def fake_start(**kwargs):
        return run

    async def fake_cancel(message_id):
        return None

    async def fake_get_thread(thread_id):
        if get_thread_raises:
            raise RuntimeError("transient poll failure")
        return SimpleNamespace(messages=[resolved_message] if resolved_message else [])

    return SimpleNamespace(
        chat=SimpleNamespace(start=fake_start, cancel=fake_cancel),
        threads=SimpleNamespace(get=fake_get_thread),
    )


def _resolved(status, content="FINAL ANSWER: 42", cost=None, files=None):
    return SimpleNamespace(
        id="m1", status=status, content=content,
        files=files or [], events=[{"name": "result", "data": {"cost": cost, "files": files or []}}],
    )


# ---- recovery when the server actually succeeded -----------------------------

def test_poll_recovers_success_after_stream_stalls():
    resolved = _resolved(MessageStatus.success, content="FINAL ANSWER: 42", cost={"total": "0.01"})
    client = _fake_client(_NeverEndingRun(), resolved_message=resolved)

    result = asyncio.run(run_task(client, "agent-1", "hello", timeout_s=5, idle_timeout_s=1))

    assert result.status == "success"
    assert result.recovered_via_poll is True
    assert result.reply == "FINAL ANSWER: 42"
    assert result.cost == {"total": "0.01"}
    assert result.error is None


def test_poll_recovers_failed_status_as_agent_error():
    resolved = _resolved(MessageStatus.failed, content="")
    client = _fake_client(_NeverEndingRun(), resolved_message=resolved)

    result = asyncio.run(run_task(client, "agent-1", "hello", timeout_s=5, idle_timeout_s=1))

    assert result.status == "agent_error"
    assert result.recovered_via_poll is True
    assert "failed" in result.error


# ---- a genuinely still-running message is left alone --------------------------

def test_poll_does_not_resolve_while_message_still_running():
    still_running = _resolved(MessageStatus.running, content="")
    client = _fake_client(_NeverEndingRun(), resolved_message=still_running)

    result = asyncio.run(run_task(client, "agent-1", "hello", timeout_s=3, idle_timeout_s=1, drain_timeout_s=0.5))

    # the poll kept saying "running", so this falls through to a genuine timeout,
    # never a false success
    assert result.status == "timeout"
    assert result.recovered_via_poll is False


def test_poll_failure_itself_does_not_crash_the_task():
    client = _fake_client(_NeverEndingRun(), get_thread_raises=True)

    result = asyncio.run(run_task(client, "agent-1", "hello", timeout_s=3, idle_timeout_s=1, drain_timeout_s=0.5))

    assert result.status == "timeout"
    assert result.recovered_via_poll is False


# ---- the normal (non-stalled) path is unaffected -------------------------------

def test_normal_stream_completion_is_unaffected():
    """The stream finishing on its own (no stall, no poll needed) must still take
    the pre-existing fallback path unchanged: no Result event ever arrived, so the
    reply still comes from run.text() and the status is agent_error, not a false
    success and not a poll recovery."""

    class _EmptyRun:
        def __init__(self):
            self.thread = SimpleNamespace(id="t1")
            self.message_id = "m1"

        def __aiter__(self):
            return self

        async def __anext__(self):
            raise StopAsyncIteration

        async def text(self):
            return "some partial reply"

    client = _fake_client(_EmptyRun())

    result = asyncio.run(run_task(client, "agent-1", "hello", timeout_s=5, idle_timeout_s=1))

    assert result.recovered_via_poll is False
    assert result.status == "agent_error"  # no Result event -> t_result stays None
    assert result.reply == "some partial reply"


# ---- external cancellation (e.g. Ctrl+C mid-attempt) must not leak the consume task ----

def test_cancelling_run_task_from_outside_cleans_up_the_consume_task():
    """run_task's internal stream consumer is wrapped in asyncio.shield() so it survives
    our own idle/drain waits -- but that also means it survives run_task itself being
    cancelled from outside, unless run_task's cleanup explicitly stops it. A leaked task
    would keep calling on_event() after we return, including trying to write to a sink
    we've already closed."""
    client = _fake_client(_NeverEndingRun())

    async def scenario():
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(
                run_task(client, "agent-1", "hello", timeout_s=100, idle_timeout_s=50),
                timeout=0.3,
            )
        await asyncio.sleep(0.05)  # let the cancellation finish propagating
        leftover = [
            t for t in asyncio.all_tasks()
            if not t.done() and t is not asyncio.current_task()
        ]
        assert leftover == []

    asyncio.run(scenario())
