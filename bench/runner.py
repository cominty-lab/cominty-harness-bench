"""Run orchestration: resume, budget guard, per-attempt scoring and recording.

- `infra_error`: the Cominty API or the network failed (raised inside
  bench.client.run_task, which catches it and returns this status itself).
- `bench_error`: *our* side failed -- an attachment upload, a file download, or
  anything else in this module's own orchestration code raised. A single such
  failure must never bring down the whole run but no baseline should be accepted
  while `bench_error`'s count is nonzero.

Both are excluded from score denominators (bench.stats) and from the cumulative
cost the budget guard tracks.
"""
from __future__ import annotations

import asyncio
import json
import mimetypes
import os
import subprocess
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bench.config import Settings, model_name, resolved_agent_name
from bench.gaia import GaiaTask, build_prompt, extract_answer
from bench.scoring import score

_CANARY_PROMPT = "Reply with exactly one word: PONG"


class ResumeMismatch(RuntimeError):
    """--resume was asked for a run dir whose metadata doesn't match these settings."""


# lazy real deps

def _lazy_run_task(client: Any, agent_id: str, message: str, **kwargs: Any) -> Awaitable[Any]:
    from bench.client import run_task as _f
    return _f(client, agent_id, message, **kwargs)


def _lazy_ensure_agent(client: Any, name: str, model_name_: str) -> Awaitable[str]:
    from bench.client import ensure_agent as _f
    return _f(client, name, model_name_)


def _lazy_upload_file(path: Path, mimetype: str = "application/octet-stream") -> str:
    from bench.client import upload_file as _f
    return _f(path, mimetype)


def _lazy_download_file(file_id: str, dest: Path) -> Path:
    from bench.client import download_file as _f
    return _f(file_id, dest)


def _lazy_make_client() -> Any:
    from cominty_sdk import AsyncCominty
    return AsyncCominty()


@dataclass
class Deps:
    """Injectable I/O. Tests pass fakes here instead of touching the network."""
    run_task: Callable[..., Awaitable[Any]] = _lazy_run_task
    ensure_agent: Callable[..., Awaitable[str]] = _lazy_ensure_agent
    upload_file: Callable[..., str] = _lazy_upload_file
    download_file: Callable[..., Path] = _lazy_download_file
    make_client: Callable[[], Any] = _lazy_make_client


# jsonl helpers

def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def latest_attempts(rows: list[dict]) -> dict[tuple[str, int], dict]:
    """Keep only the latest row per (task_id, attempt) -- a --retry-infra re-run's
    newest line wins over the earlier infra_error line it replaces."""
    out: dict[tuple[str, int], dict] = {}
    for r in rows:
        out[(r["task_id"], r["attempt"])] = r
    return out


def _now_ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def _guess_mimetype(path: Path) -> str:
    mimetype, _ = mimetypes.guess_type(str(path))
    return mimetype or "application/octet-stream"


def _git_info() -> tuple[str, bool]:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"], capture_output=True, text=True, check=True, timeout=10
            ).stdout.strip()
        )
        return sha, dirty
    except Exception:
        return "unknown", False


def _sdk_version() -> str:
    try:
        import cominty_sdk
        return getattr(cominty_sdk, "__version__", "unknown")
    except Exception:
        return "unknown"


def _dataset_revisions() -> dict:
    path = Path("data/revisions.json")
    if not path.exists():
        return {"dataset_revision": None, "verified_revision": None}
    try:
        data = json.loads(path.read_text())
        return {"dataset_revision": data.get("gaia_revision"), "verified_revision": data.get("verified_revision")}
    except Exception:
        return {"dataset_revision": None, "verified_revision": None}


def _metadata_core(s: Settings) -> dict:
    """Fields that must match to resume into the same run dir."""
    return {
        "base_url": s.base_url,
        "model": model_name(s),
        "subset": s.subset,
        "attempts": s.attempts,
        "timeout_s": s.timeout_s,
    }


def _write_metadata(run_dir: Path, metadata: dict) -> None:
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))


# main entry point

async def run(
    settings: Settings,
    subset: list[GaiaTask],
    *,
    run_dir: Path | None = None,
    retry_infra: bool = False,
    deps: Deps | None = None,
) -> Path:
    deps = deps or Deps()

    if run_dir is None:
        run_dir = Path("runs") / f"gaia-{_now_ts()}-{settings.label}"
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = run_dir / "metadata.json"
    is_new_run = not metadata_path.exists()

    if is_new_run:
        sha, dirty = _git_info()
        metadata = {
            "benchmark": "gaia-2023-validation",
            "run_id": run_dir.name,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "finished_at": None,
            "status": "running",
            "base_url": settings.base_url,
            "model": model_name(settings),
            "agent_name": resolved_agent_name(settings),
            "agent_id": None,
            "subset": settings.subset,
            "n_tasks": len(subset),
            "attempts": settings.attempts,
            "concurrency": settings.concurrency,
            "timeout_s": settings.timeout_s,
            "idle_timeout_s": settings.idle_timeout_s,
            "drain_timeout_s": settings.drain_timeout_s,
            "max_cost_usd": settings.max_cost_usd,
            "label": settings.label,
            "harness_version": settings.harness_version,
            "pricing_file": settings.pricing,
            "canary_input_tokens": None,
            "sdk_version": _sdk_version(),
            "bench_git_sha": sha,
            "bench_git_dirty": dirty,
            **_dataset_revisions(),
        }
        _write_metadata(run_dir, metadata)
    else:
        existing = json.loads(metadata_path.read_text())
        wanted = _metadata_core(settings)
        mismatched = {k: (wanted[k], existing.get(k)) for k in wanted if wanted[k] != existing.get(k)}
        if mismatched:
            raise ResumeMismatch(f"--resume settings differ from the run's metadata: {mismatched}")
        metadata = existing
        metadata["status"] = "running"
        _write_metadata(run_dir, metadata)

    events_dir = run_dir / "events"
    events_dir.mkdir(exist_ok=True)
    tasks_path = run_dir / "tasks.jsonl"

    latest = latest_attempts(_read_jsonl(tasks_path))

    work: list[tuple[GaiaTask, int]] = []
    for task in subset:
        for attempt in range(1, settings.attempts + 1):
            prev = latest.get((task.task_id, attempt))
            if prev is None:
                work.append((task, attempt))
            elif retry_infra and prev.get("status") in ("infra_error", "bench_error"):
                work.append((task, attempt))

    canary_needs_retry = metadata.get("canary_input_tokens") is None
    if not work and not canary_needs_retry:
        metadata["status"] = "completed"
        metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
        _write_metadata(run_dir, metadata)
        return run_dir

    pricing_table = None
    try:
        from bench.pricing import load_pricing_table
        pricing_table = load_pricing_table(settings.pricing)
    except Exception:
        pricing_table = None 

    cost_spent = sum(
        float(r["cost"]["total"])
        for r in latest.values()
        if r.get("cost") and r["cost"].get("total") is not None
    )
    budget_hit = asyncio.Event()
    cost_lock = asyncio.Lock()
    file_lock = asyncio.Lock()
    sem = asyncio.Semaphore(settings.concurrency)

    async with deps.make_client() as client:
        agent_id = await deps.ensure_agent(client, resolved_agent_name(settings), model_name(settings))
        metadata["agent_name"] = resolved_agent_name(settings)
        metadata["agent_id"] = agent_id

        # Not gated on is_new_run: a canary that failed on a since-interrupted run must
        # still be retryable on --resume, not stuck at None forever.
        if metadata.get("canary_input_tokens") is None:
            try:
                canary = await deps.run_task(
                    client, agent_id, _CANARY_PROMPT, timeout_s=settings.timeout_s,
                    idle_timeout_s=settings.idle_timeout_s, drain_timeout_s=settings.drain_timeout_s,
                )
                metadata["canary_input_tokens"] = (canary.cost or {}).get("input_tokens")
            except Exception as e:
                metadata["canary_input_tokens"] = None
                metadata["canary_error"] = f"{type(e).__name__}: {e}"
        _write_metadata(run_dir, metadata)

        async def write_row(task: GaiaTask, attempt: int, has_attachment: bool, attachment_type: str | None, fields: dict) -> None:
            nonlocal cost_spent
            row = {
                "task_id": task.task_id,
                "level": task.level,
                "attempt": attempt,
                "status": "bench_error",
                "extracted_answer": None,
                "extracted_by": None,
                "correct": False,
                "correct_verified": False,
                "in_verified": task.verified,
                "has_attachment": has_attachment,
                "attachment_type": attachment_type,
                "cost": None,
                "cost_fixed": None,
                "reasoning_tokens": None,
                "t_first_event": None,
                "t_result": None,
                "t_total": None,
                "n_llm_steps": 0,
                "n_tool_calls": 0,
                "n_tool_errors": 0,
                "tools": {},
                "files": [],
                "thread_id": None,
                "playground_url": None,
                "error": None,
                "recovered_via_poll": False,
            }
            row.update(fields)
            row["finished_at"] = datetime.now(timezone.utc).isoformat()

            async with cost_lock:
                cost = row.get("cost")
                if cost and cost.get("total") is not None:
                    cost_spent += float(cost["total"])
                if cost_spent >= settings.max_cost_usd:
                    budget_hit.set()

            async with file_lock:
                with open(tasks_path, "a") as fh:
                    fh.write(json.dumps(row, default=str) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())

        async def process(task: GaiaTask, attempt: int) -> None:
            async with sem:
                if budget_hit.is_set():
                    return  # never scheduled; resumable later, never silently dropped

                has_attachment = task.file_path is not None
                attachment_type = task.file_path.suffix.lower() if has_attachment else None

                file_ids = None
                if has_attachment:
                    try:
                        file_id = await asyncio.to_thread(
                            deps.upload_file, task.file_path, _guess_mimetype(task.file_path)
                        )
                        file_ids = [file_id]
                    except Exception:
                        try:
                            file_id = await asyncio.to_thread(deps.upload_file, task.file_path, "application/octet-stream")
                            file_ids = [file_id]
                        except Exception as e:
                            await write_row(task, attempt, has_attachment, attachment_type, {
                                "status": "bench_error", "error": f"upload: {type(e).__name__}: {e}",
                            })
                            return

                try:
                    prompt = build_prompt(task)
                    events_path = events_dir / f"{task.task_id}_a{attempt}.jsonl"
                    result = await deps.run_task(
                        client, agent_id, prompt,
                        file_ids=file_ids, timeout_s=settings.timeout_s,
                        idle_timeout_s=settings.idle_timeout_s, drain_timeout_s=settings.drain_timeout_s,
                        events_path=events_path,
                    )

                    extracted_answer, extracted_by = extract_answer(result.reply)
                    is_success = result.status == "success"
                    correct = score(extracted_answer, task.gold) if is_success else False
                    correct_verified = (
                        score(extracted_answer, task.gold_verified) if is_success and task.verified else False
                    )

                    cost_fixed = None
                    if pricing_table is not None and result.cost:
                        try:
                            from bench.pricing import fixed_cost
                            cost_fixed = fixed_cost(result.cost, model_name(settings), pricing_table)
                        except Exception:
                            cost_fixed = None

                    produced_files = []
                    for f in result.files or []:
                        file_id = f.get("id")
                        # file_name comes from the API response: untrusted. Path(...).name
                        # strips any directory components (incl. "../" or a leading "/",
                        # which pathlib would otherwise treat as replacing the whole path)
                        # before it's used to build a filesystem path.
                        file_name = Path(f.get("name") or file_id).name or file_id
                        dest = run_dir / "files" / task.task_id / f"a{attempt}" / file_name
                        try:
                            await asyncio.to_thread(deps.download_file, file_id, dest)
                        except Exception:
                            pass  # best effort; the row below still records the file id/name
                        produced_files.append({"id": file_id, "name": file_name})

                    await write_row(task, attempt, has_attachment, attachment_type, {
                        "status": result.status,
                        "extracted_answer": extracted_answer,
                        "extracted_by": extracted_by,
                        "correct": correct,
                        "correct_verified": correct_verified,
                        "cost": result.cost,
                        "cost_fixed": cost_fixed,
                        "reasoning_tokens": (result.cost or {}).get("reasoning_tokens"),
                        "t_first_event": result.t_first_event,
                        "t_result": result.t_result,
                        "t_total": result.t_total,
                        "n_llm_steps": result.n_llm_steps,
                        "n_tool_calls": result.n_tool_calls,
                        "n_tool_errors": result.n_tool_errors,
                        "tools": result.tools,
                        "files": produced_files,
                        "thread_id": result.thread_id,
                        "playground_url": result.playground_url,
                        "error": result.error,
                        "recovered_via_poll": result.recovered_via_poll,
                    })
                except Exception as e:
                    await write_row(task, attempt, has_attachment, attachment_type, {
                        "status": "bench_error", "error": f"{type(e).__name__}: {e}",
                    })

        try:
            await asyncio.gather(*(process(task, attempt) for task, attempt in work))
        except asyncio.CancelledError:
            metadata["status"] = "interrupted"
            metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
            _write_metadata(run_dir, metadata)
            raise

    metadata["status"] = "stopped_budget" if budget_hit.is_set() else "completed"
    metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
    _write_metadata(run_dir, metadata)
    return run_dir
