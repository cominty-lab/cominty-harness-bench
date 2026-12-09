"""Reusable Cominty client for the benchmark runner.

run_task() sends one task in a new thread, always reads the stream to the end,
and returns everything we record per task (events, timings, cost, tools, files).

Quick check:  uv run python -m bench.client
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from cominty_sdk import AsyncCominty, MessageStatus, events

load_dotenv()

def base_url() -> str:
    return os.environ.get("COMINTY_BASE_URL", "https://ds.cominty.com").rstrip("/")


def playground_url(thread_id: str) -> str:
    """Defaults to production; override with COMINTY_PLAYGROUND_URL when base_url()
    points at a local stack or another environment, so recorded links stay correct."""
    template = os.environ.get("COMINTY_PLAYGROUND_URL") or "https://platform.cominty.ai/playground?thread={}"
    return template.format(thread_id)


def _headers() -> dict[str, str]:
    return {"x-cominty-token": os.environ["COMINTY_API_KEY"]}


def _uid() -> dict[str, str]:
    return {"user_id": os.environ["COMINTY_USER_ID"]}


def dump(o: Any) -> Any:
    if hasattr(o, "model_dump"):
        try:
            return o.model_dump(mode="json")
        except TypeError:
            return o.model_dump()
    return {"repr": repr(o)}


# setup helpers

def resolve_model_id(name: str) -> str:
    """'GPT-6 Luna (High)' -> model id (ids may differ per environment)."""
    r = httpx.get(f"{base_url()}/agents/models", headers=_headers(), timeout=30)
    r.raise_for_status()
    for m in r.json():
        if m["name"] == name:
            return m["id"]
    raise ValueError(f"model not found: {name!r}")


async def ensure_agent(client: AsyncCominty, name: str, model_name: str) -> str:
    """Return the id of agent `name`, creating it (single model, no instructions) if absent."""
    expected_id = await asyncio.to_thread(resolve_model_id, model_name)
    r = await asyncio.to_thread(httpx.get, f"{base_url()}/agents", headers=_headers(), timeout=30)
    r.raise_for_status()
    for a in r.json():
        if a.get("name") == name:
            model_ids = a.get("model_ids")
            if model_ids is not None and model_ids != [expected_id]:
                raise RuntimeError(
                    f"agent {name!r} has models {model_ids}, expected [{expected_id}] ({model_name})"
                )
            return a.get("id") or a.get("pid")
    agent = await client.agents.create(name=name, model_ids=[expected_id])
    d = dump(agent)
    return d.get("id") or d.get("pid")


# files

def upload_file(path: str | Path, mimetype: str = "application/octet-stream") -> str:
    """3-step upload; returns a file id for `file_ids`."""
    path = Path(path)
    r = httpx.get(f"{base_url()}/chat/files/upload", headers=_headers(),
                  params={"filename": path.name, "mimetype": mimetype, **_uid()}, timeout=30)
    r.raise_for_status()
    perm = r.json()
    with open(path, "rb") as fh:  # presigned storage URL
        r2 = httpx.post(perm["url"], data=perm["fields"],
                        files={"file": (path.name, fh, mimetype)}, timeout=120)
    r2.raise_for_status()
    key = perm.get("key") or perm["fields"].get("key")
    r3 = httpx.post(f"{base_url()}/chat/files", headers=_headers(), params=_uid(),
                    json={"etag": r2.headers.get("ETag"), "key": key}, timeout=30)
    r3.raise_for_status()
    return r3.json()["id"]


def download_file(file_id: str, dest: str | Path) -> Path:
    r = httpx.get(f"{base_url()}/chat/files/{file_id}", headers=_headers(), params=_uid(), timeout=30)
    r.raise_for_status()
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    download_resp = httpx.get(r.json(), timeout=120)  # presigned URL
    download_resp.raise_for_status()
    dest.write_bytes(download_resp.content)
    return dest


# one task

@dataclass
class TaskResult:
    status: str = "pending"          # success | timeout | infra_error | agent_error
    error: str | None = None
    thread_id: str | None = None
    message_id: str | None = None
    playground_url: str | None = None
    reply: str | None = None
    files: list[dict] = field(default_factory=list)
    cost: dict | None = None          # input/cached/output tokens + USD, from Result event
    t_first_event: float | None = None
    t_result: float | None = None     # answer available
    t_total: float | None = None      # stream fully drained
    n_events: int = 0
    n_llm_steps: int = 0
    n_tool_calls: int = 0
    n_tool_errors: int = 0            # from `error` only: undercounts real failures
    tools: dict[str, int] = field(default_factory=dict)
    recovered_via_poll: bool = False  

    def to_json(self) -> dict:
        return asdict(self)


def _extract_cost_and_files(raw_events: list[dict] | None) -> tuple[dict | None, list[dict]]:
    """Best-effort: find the Result-equivalent entry in a polled message's raw
    event history (same shape on_event parses live). Must never raise -- if the
    shape doesn't match what we expect, just degrade to (None, [])."""
    if not raw_events:
        return None, []
    for ev in reversed(raw_events):
        if not isinstance(ev, dict):
            continue
        data = ev.get("data")
        if isinstance(data, dict) and "cost" in data:
            return data.get("cost"), data.get("files") or []
    return None, []


async def run_task(client: AsyncCominty, agent_id: str, message: str, *,
                   file_ids: list[str] | None = None, timeout_s: float = 900,
                   idle_timeout_s: float = 90, drain_timeout_s: float = 60,
                   events_path: str | Path | None = None) -> TaskResult:
    """Run one task in a new thread. """
    res, tools = TaskResult(), Counter()
    t0 = time.perf_counter()
    last_event_at = t0
    sink = None
    task: asyncio.Task | None = None

    def on_event(ev: Any) -> None:
        nonlocal last_event_at
        dt = time.perf_counter() - t0
        last_event_at = time.perf_counter()
        res.n_events += 1
        if res.t_first_event is None:
            res.t_first_event = round(dt, 3)
        d = dump(ev)
        if sink:
            sink.write(json.dumps({"t": round(dt, 3), "type": type(ev).__name__, "event": d},
                                  default=str) + "\n")
        if isinstance(ev, events.LlmStep) and ev.status == "success":
            res.n_llm_steps += 1
        elif isinstance(ev, events.ToolCall) and ev.status != "running":
            data = d.get("data") or {}
            res.n_tool_calls += 1
            tools[data.get("name", "?")] += 1
            if data.get("error") or ev.status not in ("success",):
                res.n_tool_errors += 1
        elif isinstance(ev, events.Result):
            res.t_result = round(dt, 3)
            data = dump(ev.data)
            res.cost, res.files = data.get("cost"), data.get("files") or []

    async def consume(run: Any) -> None:
        async for ev in run:
            on_event(ev)

    try:
        sink = open(events_path, "w") if events_path else None
        kwargs = {"file_ids": file_ids} if file_ids else {}
        run = await client.chat.start(agent_id=agent_id, message=message, **kwargs)
        res.thread_id, res.message_id = run.thread.id, run.message_id
        res.playground_url = playground_url(run.thread.id)
        task = asyncio.create_task(consume(run))

        polled = None
        while True:
            remaining = timeout_s - (time.perf_counter() - t0)
            if remaining <= 0:
                break
            try:
                await asyncio.wait_for(asyncio.shield(task), min(idle_timeout_s, remaining))
                break  
            except asyncio.TimeoutError:
                if time.perf_counter() - last_event_at < idle_timeout_s:
                    continue  
                try:
                    thread = await client.threads.get(run.thread.id)
                    candidate = next((m for m in thread.messages if str(m.id) == str(res.message_id)), None)
                except Exception:
                    candidate = None
                if candidate is not None and candidate.status not in (MessageStatus.pending, MessageStatus.running):
                    polled = candidate
                    break

        if polled is not None:
            res.recovered_via_poll = True
            res.reply = polled.content
            cost, files_from_events = _extract_cost_and_files(polled.events)
            res.cost = res.cost or cost
            res.files = [dump(f) for f in polled.files] if polled.files else files_from_events
            res.t_result = res.t_result if res.t_result is not None else round(time.perf_counter() - t0, 3)
            if polled.status == MessageStatus.success:
                res.status = "success"
            else:
                res.status = "agent_error"
                res.error = f"message status={polled.status.value} (recovered via threads.get after the stream stalled)"
        elif not task.done():
            res.status, res.error = "timeout", f"no result after {timeout_s}s"
            try:
                await client.chat.cancel(run.message_id)
            except Exception as e:  # already finished, etc.
                res.error += f" (cancel: {type(e).__name__}: {e})"
            try:
                await asyncio.wait_for(task, drain_timeout_s)
            except Exception:
                pass  # finally below cancels and drains it either way
            try:
                await asyncio.sleep(2)
                thread = await client.threads.get(run.thread.id)
                candidate = next((m for m in thread.messages if str(m.id) == str(res.message_id)), None)
                if candidate is not None:
                    cost, _ = _extract_cost_and_files(candidate.events)
                    res.cost = res.cost or cost
            except Exception:
                pass  

        if res.status == "pending":
            res.reply = await run.text()
            res.status = "success" if res.t_result is not None else "agent_error"
    except Exception as e: 
        res.status, res.error = "infra_error", f"{type(e).__name__}: {str(e)[:300]}"
    finally:
        res.t_total = round(time.perf_counter() - t0, 3)
        res.tools = dict(tools)
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except BaseException:
                pass
        if sink:
            sink.close()
    return res


# self-test

async def _selftest() -> None:
    from bench.config import load_settings, model_name, resolved_agent_name

    settings = load_settings()
    async with AsyncCominty() as client:
        agent_id = await ensure_agent(client, resolved_agent_name(settings), model_name(settings))
        out = Path("explore/out")
        out.mkdir(parents=True, exist_ok=True)
        r = await run_task(client, agent_id,
                           "Use Python to compute 2**100 mod 97. Reply with just the number.",
                           events_path=out / "client_selftest_events.jsonl", timeout_s=120)
        print(json.dumps(r.to_json(), indent=2, default=str))


if __name__ == "__main__":
    asyncio.run(_selftest())
