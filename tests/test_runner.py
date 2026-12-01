"""Runner orchestration, exercised entirely with fakes -- no network, no real SDK."""
import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from bench.config import load_settings
from bench.gaia import GaiaTask
from bench.runner import _CANARY_PROMPT, Deps, ResumeMismatch, latest_attempts, run


# ---------------------------------------------------------------- fakes

@dataclass
class FakeTaskResult:
    status: str = "success"
    error: str | None = None
    thread_id: str = "thread-1"
    message_id: str = "msg-1"
    playground_url: str = "http://playground/thread-1"
    reply: str | None = "FINAL ANSWER: 42"
    files: list = field(default_factory=list)
    cost: dict | None = field(default_factory=lambda: {"input_tokens": 100, "cached_tokens": 0, "output_tokens": 50, "total": "0.1"})
    t_first_event: float = 0.1
    t_result: float = 1.0
    t_total: float = 1.1
    n_llm_steps: int = 1
    n_tool_calls: int = 0
    n_tool_errors: int = 0
    tools: dict = field(default_factory=dict)
    recovered_via_poll: bool = False


class FakeClientCtx:
    async def __aenter__(self):
        return "fake-client"

    async def __aexit__(self, *exc):
        return False


def make_deps(run_task_fn, upload_file_fn=None, download_file_fn=None):
    return Deps(
        run_task=run_task_fn,
        ensure_agent=_fake_ensure_agent,
        upload_file=upload_file_fn or (lambda path, mimetype="application/octet-stream": f"file-{Path(path).name}"),
        download_file=download_file_fn or (lambda file_id, dest: _write_dummy(dest)),
        make_client=lambda: FakeClientCtx(),
    )


async def _fake_ensure_agent(client, name, model_name_):
    return "agent-1"


def _write_dummy(dest: Path) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("dummy")
    return dest


def task(task_id, *, level=1, gold="42", file_path=None, verified=True, gold_verified="42"):
    return GaiaTask(
        task_id=task_id, level=level, question=f"Q for {task_id}?", gold=gold,
        file_path=file_path, verified=verified, gold_verified=gold_verified,
    )


def read_rows(run_dir: Path) -> list[dict]:
    path = Path(run_dir) / "tasks.jsonl"
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def with_canary(real_fn, canary_result=None):
    """Wrap a fake run_task so the one extra canary call a *new* run makes doesn't
    have to be handled by every test's own fake."""
    canary_result = canary_result or FakeTaskResult()

    async def wrapped(client, agent_id, message, *, file_ids=None, timeout_s=900, events_path=None, **kwargs):
        if message == _CANARY_PROMPT:
            return canary_result
        return await real_fn(client, agent_id, message, file_ids=file_ids, timeout_s=timeout_s, events_path=events_path)

    return wrapped


# ---------------------------------------------------------------- tests

def test_basic_run_writes_rows_and_scores(tmp_path):
    results = {"t1": FakeTaskResult(reply="FINAL ANSWER: 42"), "t2": FakeTaskResult(reply="FINAL ANSWER: wrong")}

    async def real_run_task(client, agent_id, message, *, file_ids=None, timeout_s=900, events_path=None, **kwargs):
        task_id = "t1" if "Q for t1" in message else "t2"
        return results[task_id]

    settings = load_settings(subset="full", attempts=1, concurrency=2)
    subset = [task("t1", gold="42"), task("t2", gold="42")]
    deps = make_deps(with_canary(real_run_task))

    run_dir = asyncio.run(run(settings, subset, run_dir=tmp_path / "run1", deps=deps))

    rows = {r["task_id"]: r for r in read_rows(run_dir)}
    assert rows["t1"]["correct"] is True
    assert rows["t2"]["correct"] is False
    metadata = json.loads((run_dir / "metadata.json").read_text())
    assert metadata["status"] == "completed"
    assert metadata["idle_timeout_s"] == settings.idle_timeout_s
    assert metadata["drain_timeout_s"] == settings.drain_timeout_s
    assert metadata["agent_id"] == "agent-1"
    assert metadata["agent_name"] == "bench-luna-high"  # known agent, reused not re-derived
    assert metadata["canary_input_tokens"] == 100
    assert metadata["sdk_version"]
    assert "bench_git_sha" in metadata and "bench_git_dirty" in metadata
    assert "dataset_revision" in metadata and "verified_revision" in metadata


def test_resume_skips_already_done_tasks(tmp_path):
    call_count = 0

    async def real_run_task(client, agent_id, message, *, file_ids=None, timeout_s=900, events_path=None, **kwargs):
        nonlocal call_count
        call_count += 1
        return FakeTaskResult()

    settings = load_settings(subset="full", attempts=1, concurrency=2)
    subset = [task("t1"), task("t2")]
    deps = make_deps(with_canary(real_run_task))

    run_dir = tmp_path / "run1"
    asyncio.run(run(settings, subset, run_dir=run_dir, deps=deps))
    assert call_count == 2  # the canary call doesn't go through real_run_task

    # Second run against the same dir and settings must not re-run finished attempts,
    # and being a resume (not a new run), must not fire the canary again either.
    asyncio.run(run(settings, subset, run_dir=run_dir, deps=deps))
    assert call_count == 2
    assert len(read_rows(run_dir)) == 2


def test_resume_rejects_mismatched_settings(tmp_path):
    async def real_run_task(client, agent_id, message, *, file_ids=None, timeout_s=900, events_path=None, **kwargs):
        return FakeTaskResult()

    settings_a = load_settings(subset="full", attempts=1, base_url="http://a")
    settings_b = load_settings(subset="full", attempts=1, base_url="http://b")
    subset = [task("t1")]
    deps = make_deps(with_canary(real_run_task))

    run_dir = tmp_path / "run1"
    asyncio.run(run(settings_a, subset, run_dir=run_dir, deps=deps))

    with pytest.raises(ResumeMismatch):
        asyncio.run(run(settings_b, subset, run_dir=run_dir, deps=deps))


def test_retry_infra_reruns_only_infra_error_attempts(tmp_path):
    async def real_run_task_first(client, agent_id, message, *, file_ids=None, timeout_s=900, events_path=None, **kwargs):
        return FakeTaskResult(status="infra_error", error="boom", reply=None, cost=None)

    settings = load_settings(subset="full", attempts=1, concurrency=2)
    subset = [task("t1")]
    run_dir = tmp_path / "run1"
    asyncio.run(run(settings, subset, run_dir=run_dir, deps=make_deps(with_canary(real_run_task_first))))
    assert read_rows(run_dir)[0]["status"] == "infra_error"

    # Without --retry-infra, a resume must not touch the failed attempt.
    calls = {"n": 0}

    async def real_run_task_should_not_run(client, agent_id, message, *, file_ids=None, timeout_s=900, events_path=None, **kwargs):
        calls["n"] += 1
        return FakeTaskResult()

    asyncio.run(run(settings, subset, run_dir=run_dir, deps=make_deps(with_canary(real_run_task_should_not_run))))
    assert calls["n"] == 0
    assert len(read_rows(run_dir)) == 1  # no new line appended

    # With --retry-infra, it does get re-run and the new line wins in latest_attempts.
    async def real_run_task_retry(client, agent_id, message, *, file_ids=None, timeout_s=900, events_path=None, **kwargs):
        return FakeTaskResult(status="success", reply="FINAL ANSWER: 42")

    asyncio.run(run(settings, subset, run_dir=run_dir, retry_infra=True, deps=make_deps(with_canary(real_run_task_retry))))
    rows = read_rows(run_dir)
    assert len(rows) == 2  # history kept: both the infra_error line and the retry line
    latest = latest_attempts(rows)
    assert latest[("t1", 1)]["status"] == "success"
    assert latest[("t1", 1)]["correct"] is True


def test_retry_infra_also_reruns_bench_error_attempts(tmp_path):
    settings = load_settings(subset="full", attempts=1, concurrency=2)
    subset = [task("t1", file_path=Path("data/gaia/validation/missing.txt"))]
    run_dir = tmp_path / "run1"

    async def real_run_task(client, agent_id, message, *, file_ids=None, timeout_s=900, events_path=None, **kwargs):
        return FakeTaskResult()

    def failing_upload(path, mimetype="application/octet-stream"):
        raise OSError("disk on fire")

    asyncio.run(run(settings, subset, run_dir=run_dir, deps=make_deps(with_canary(real_run_task), upload_file_fn=failing_upload)))
    assert read_rows(run_dir)[0]["status"] == "bench_error"

    asyncio.run(run(
        settings, subset, run_dir=run_dir, retry_infra=True,
        deps=make_deps(with_canary(real_run_task)),  # upload now works
    ))
    latest = latest_attempts(read_rows(run_dir))
    assert latest[("t1", 1)]["status"] == "success"


def test_budget_guard_stops_scheduling_new_items(tmp_path):
    async def real_run_task(client, agent_id, message, *, file_ids=None, timeout_s=900, events_path=None, **kwargs):
        return FakeTaskResult(cost={"input_tokens": 1, "cached_tokens": 0, "output_tokens": 1, "total": "0.5"})

    settings = load_settings(subset="full", attempts=1, concurrency=2, max_cost_usd=0.9)
    subset = [task(f"t{i}") for i in range(5)]
    run_dir = tmp_path / "run1"

    asyncio.run(run(settings, subset, run_dir=run_dir, deps=make_deps(with_canary(real_run_task))))

    rows = read_rows(run_dir)
    assert 1 <= len(rows) < 5  # stopped well before exhausting the subset
    metadata = json.loads((run_dir / "metadata.json").read_text())
    assert metadata["status"] == "stopped_budget"


def test_attempts_multiplier_runs_each_task_k_times(tmp_path):
    async def real_run_task(client, agent_id, message, *, file_ids=None, timeout_s=900, events_path=None, **kwargs):
        return FakeTaskResult()

    settings = load_settings(subset="full", attempts=3, concurrency=3)
    subset = [task("t1")]
    run_dir = tmp_path / "run1"

    asyncio.run(run(settings, subset, run_dir=run_dir, deps=make_deps(with_canary(real_run_task))))
    rows = read_rows(run_dir)
    assert sorted(r["attempt"] for r in rows) == [1, 2, 3]


def test_agent_failure_on_attachment_is_not_infra_error(tmp_path):
    """The agent being unable to use an attached file is a real result, not a
    delivery failure: it must be scored agent_error/false, never skipped or
    reclassified as infra_error."""

    async def real_run_task(client, agent_id, message, *, file_ids=None, timeout_s=900, events_path=None, **kwargs):
        assert file_ids == ["file-notes.wav"]
        return FakeTaskResult(status="agent_error", reply="I cannot process audio files.", cost=None, t_result=None)

    settings = load_settings(subset="full", attempts=1, concurrency=2)
    subset = [task("t1", file_path=Path("data/gaia/validation/notes.wav"))]
    run_dir = tmp_path / "run1"

    asyncio.run(run(settings, subset, run_dir=run_dir, deps=make_deps(with_canary(real_run_task))))
    row = read_rows(run_dir)[0]
    assert row["status"] == "agent_error"
    assert row["correct"] is False
    assert row["has_attachment"] is True
    assert row["attachment_type"] == ".wav"


def test_upload_falls_back_to_octet_stream_mimetype(tmp_path):
    attempts_seen = []

    def flaky_upload(path, mimetype="application/octet-stream"):
        attempts_seen.append(mimetype)
        if mimetype != "application/octet-stream":
            raise ValueError(f"rejected mimetype {mimetype}")
        return f"file-{Path(path).name}"

    async def real_run_task(client, agent_id, message, *, file_ids=None, timeout_s=900, events_path=None, **kwargs):
        assert file_ids == ["file-notes.wav"]
        return FakeTaskResult()

    settings = load_settings(subset="full", attempts=1, concurrency=2)
    subset = [task("t1", file_path=Path("data/gaia/validation/notes.wav"))]
    run_dir = tmp_path / "run1"

    asyncio.run(run(settings, subset, run_dir=run_dir, deps=make_deps(with_canary(real_run_task), upload_file_fn=flaky_upload)))

    assert len(attempts_seen) == 2  # guessed mimetype first, then the octet-stream fallback
    row = read_rows(run_dir)[0]
    assert row["status"] == "success"


def test_upload_failure_on_both_attempts_is_bench_error(tmp_path):
    async def real_run_task(client, agent_id, message, *, file_ids=None, timeout_s=900, events_path=None, **kwargs):
        raise AssertionError("must not be called: upload should fail before this")

    def always_failing_upload(path, mimetype="application/octet-stream"):
        raise OSError("disk on fire")

    settings = load_settings(subset="full", attempts=1, concurrency=2)
    subset = [task("t1", file_path=Path("data/gaia/validation/notes.wav"))]
    run_dir = tmp_path / "run1"

    asyncio.run(run(settings, subset, run_dir=run_dir, deps=make_deps(with_canary(real_run_task), upload_file_fn=always_failing_upload)))

    row = read_rows(run_dir)[0]
    assert row["status"] == "bench_error"
    assert "upload" in row["error"]
    assert row["correct"] is False


def test_runner_bug_on_one_task_does_not_cancel_others(tmp_path):
    """A bug in our own code for one attempt (anything raised after the upload step)
    must not cancel the other in-flight attempts via asyncio.gather."""

    async def real_run_task(client, agent_id, message, *, file_ids=None, timeout_s=900, events_path=None, **kwargs):
        if "Q for boom" in message:
            raise RuntimeError("unexpected bug")
        return FakeTaskResult()

    settings = load_settings(subset="full", attempts=1, concurrency=3)
    subset = [task("boom"), task("ok1"), task("ok2")]
    run_dir = tmp_path / "run1"

    asyncio.run(run(settings, subset, run_dir=run_dir, deps=make_deps(with_canary(real_run_task))))

    rows = {r["task_id"]: r for r in read_rows(run_dir)}
    assert rows["boom"]["status"] == "bench_error"
    assert "unexpected bug" in rows["boom"]["error"]
    assert rows["ok1"]["status"] == "success"
    assert rows["ok2"]["status"] == "success"


def test_produced_file_name_is_sanitized_against_path_traversal(tmp_path):
    """file_name comes from the API response and is untrusted. A malicious or buggy
    value must never let a downloaded file land outside run_dir/files/..."""

    async def real_run_task(client, agent_id, message, *, file_ids=None, timeout_s=900, events_path=None):
        return FakeTaskResult(files=[{"id": "f1", "name": "../../../etc/evil.txt"}])

    downloaded_to = []

    def fake_download(file_id, dest):
        downloaded_to.append(Path(dest))
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        Path(dest).write_text("dummy")
        return dest

    settings = load_settings(subset="full", attempts=1, concurrency=2)
    subset = [task("t1")]
    run_dir = tmp_path / "run1"

    asyncio.run(run(
        settings, subset, run_dir=run_dir,
        deps=make_deps(with_canary(real_run_task), download_file_fn=fake_download),
    ))

    assert len(downloaded_to) == 1
    dest = downloaded_to[0]
    assert dest.name == "evil.txt"  # directory components stripped
    assert run_dir.resolve() in dest.resolve().parents  # stayed inside run_dir
    row = read_rows(run_dir)[0]
    assert row["files"][0]["name"] == "evil.txt"


def test_canary_is_retried_on_resume_if_it_previously_failed(tmp_path):
    """A canary that failed on the original run (left canary_input_tokens at None)
    must still get a chance to succeed on a later --resume, not stay None forever."""

    async def failing_canary_run_task(client, agent_id, message, *, file_ids=None, timeout_s=900, events_path=None, **kwargs):
        if message == _CANARY_PROMPT:
            raise RuntimeError("canary transport error")
        return FakeTaskResult()

    settings = load_settings(subset="full", attempts=1, concurrency=2)
    subset = [task("t1")]
    run_dir = tmp_path / "run1"

    asyncio.run(run(settings, subset, run_dir=run_dir, deps=make_deps(failing_canary_run_task)))
    metadata = json.loads((run_dir / "metadata.json").read_text())
    assert metadata["canary_input_tokens"] is None
    assert "canary_error" in metadata

    # Resume: nothing left to do on the one task, but the canary should retry and
    # succeed this time, rather than being skipped because is_new_run is now False.
    async def succeeding_canary_run_task(client, agent_id, message, *, file_ids=None, timeout_s=900, events_path=None, **kwargs):
        if message == _CANARY_PROMPT:
            return FakeTaskResult(cost={"input_tokens": 777, "cached_tokens": 0, "output_tokens": 1, "total": "0.001"})
        return FakeTaskResult()

    asyncio.run(run(settings, subset, run_dir=run_dir, deps=make_deps(succeeding_canary_run_task)))
    metadata = json.loads((run_dir / "metadata.json").read_text())
    assert metadata["canary_input_tokens"] == 777
