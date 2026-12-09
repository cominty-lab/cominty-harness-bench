"""Run GAIA against Anthropic's hosted "Managed Agents" beta product, 
model claude-haiku-5-5,so
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import anthropic
from dotenv import load_dotenv

from bench.gaia import GaiaTask, build_prompt, extract_answer, load_subset, load_tasks
from bench.pricing import fixed_cost, load_pricing_table
from bench.scoring import score

MODEL_LABEL = "Claude Haiku 5.5 (High)"  
PRICING_FILE = "pricing/2026-11.toml"
MODEL_ID = "claude-haiku-5-5"
TOOLSET_TYPE = "agent_toolset_20260401"
BETAS = ["managed-agents-2026-04-01"]
BASE_URL = "https://api.anthropic.com"  
SYSTEM_PROMPT = "You are a careful research assistant completing a single benchmark task. Use the available tools as needed."


def _now_ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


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


def _latest_attempts(rows: list[dict]) -> dict[tuple[str, int], dict]:
    out: dict[tuple[str, int], dict] = {}
    for r in rows:
        out[(r["task_id"], r["attempt"])] = r
    return out


def _cost_fields_from_usage(usage: dict) -> dict:
    cache_creation = usage.get("cache_creation") or {}
    cache_write = (
        (cache_creation.get("ephemeral_5m_input_tokens", 0) or 0)
        + (cache_creation.get("ephemeral_1h_input_tokens", 0) or 0)
    )
    cached = usage.get("cache_read_input_tokens", 0) or 0
    fresh = usage.get("input_tokens", 0) or 0
    output = usage.get("output_tokens", 0) or 0
    return {
        "input_tokens": fresh + cached + cache_write,
        "cached_tokens": cached,
        "cache_write_tokens": cache_write,
        "output_tokens": output,
    }


@dataclass
class Settings:
    subset: str = "smoke"
    effort: str = "high"  # Haiku 5.5's own API default is "medium"; "high" matches
                           # the convention every other comparison harness uses
    attempts: int = 1
    concurrency: int = 3  # matches Cominty's + managed_deepagent_luna's default
    timeout_s: float = 900  # matches bench/config.py's Cominty default
    label: str = "dev"
    max_cost_usd: float = 20.0


async def _ensure_agent(client: anthropic.AsyncAnthropic, effort: str) -> str:
    """Created once per run() invocation, not persisted/reused across runs"""
    agent = await client.beta.agents.create(
        name=f"gaia-bench-managed-claude-{effort}",
        model={"id": MODEL_ID, "effort": effort},
        system=SYSTEM_PROMPT,
        tools=[{"type": TOOLSET_TYPE}],
        betas=BETAS,
    )
    return agent.id


async def _one_attempt(
    client: anthropic.AsyncAnthropic, agent_id: str, task: GaiaTask,
    timeout_s: float, events_path: Path,
) -> dict:
    """One GAIA attempt = one Environment + one Session, both created fresh here
    and torn down in `finally`"""
    prompt = build_prompt(task)
    env = await client.beta.environments.create(
        name=f"gaia-bench-{task.task_id[:8]}",
        config={"type": "cloud", "networking": {"type": "unrestricted"}},
        betas=BETAS,
    )
    session = None
    try:
        resources = []
        if task.file_path is not None and task.file_path.exists():
            with open(task.file_path, "rb") as fh:
                file_obj = await client.files.upload(file=fh)
            resources = [{"type": "file", "file_id": file_obj.id, "mount_path": f"/{task.file_path.name}"}]

        session = await client.beta.sessions.create(
            agent=agent_id, environment_id=env.id, resources=resources, betas=BETAS,
        )

        async def drive() -> dict:
            n_events = 0
            idle_event = None
            stream = await client.beta.sessions.events.stream(session.id, betas=BETAS)
            async with stream:
                await client.beta.sessions.events.send(
                    session.id,
                    events=[{"type": "user.message", "content": [{"type": "text", "text": prompt}]}],
                    betas=BETAS,
                )
                with open(events_path, "w") as fh:
                    async for event in stream:
                        n_events += 1
                        fh.write(json.dumps(event.model_dump(mode="json"), default=str) + "\n")
                        fh.flush()
                        if event.type == "session.error":
                            raise RuntimeError(f"session.error: {event.error}")
                        if event.type == "session.status_idle":
                            idle_event = event
                            break
            return {"n_events": n_events, "idle_event": idle_event}

        driven = await asyncio.wait_for(drive(), timeout=timeout_s)
        idle_event = driven["idle_event"]
        if idle_event is None:
            raise RuntimeError("stream ended without a session.status_idle event")
        stop_type = idle_event.stop_reason.type
        if stop_type in ("requires_action", "retries_exhausted"):
            raise RuntimeError(f"session stopped unexpectedly ({stop_type}): {idle_event.stop_reason}")

        final = await client.beta.sessions.retrieve(session.id, betas=BETAS)
        usage_raw = final.usage.model_dump(mode="json")

        reply = ""
        for ev_dict in _read_jsonl(events_path):
            if ev_dict.get("type") == "agent.message":
                for block in ev_dict.get("content") or []:
                    if block.get("type") == "text":
                        reply += block.get("text", "")

        return {
            "reply": reply,
            "usage": usage_raw,
            "n_events": driven["n_events"],
            "stop_reason": stop_type,
        }
    finally:
        if session is not None:
            try:
                await client.beta.sessions.delete(session.id, betas=BETAS)
            except Exception:
                pass
        try:
            await client.beta.environments.delete(env.id, betas=BETAS)
        except Exception:
            pass 


async def run(settings: Settings, subset: list[GaiaTask], run_dir: Path | None = None) -> Path:
    load_dotenv()

    if run_dir is None:
        run_dir = Path("runs") / f"managed-claude-agent-{_now_ts()}-{settings.label}"
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = run_dir / "metadata.json"
    tasks_path = run_dir / "tasks.jsonl"
    events_dir = run_dir / "events"
    events_dir.mkdir(parents=True, exist_ok=True)

    sha, dirty = _git_info()
    metadata = {
        "benchmark": "gaia-2023-validation",
        "harness": "managed-claude-agent",
        "run_id": run_dir.name,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "finished_at": None,
        "status": "running",
        "base_url": BASE_URL,
        "model": MODEL_LABEL,
        "reasoning_effort": settings.effort,
        "subset": settings.subset,
        "n_tasks": len(subset),
        "attempts": settings.attempts,
        "concurrency": settings.concurrency,
        "timeout_s": settings.timeout_s,
        "max_cost_usd": settings.max_cost_usd,
        "label": settings.label,
        "harness_version": (
            f"managed-agents beta (anthropic {anthropic.__version__}), "
            f"agent_toolset_20260401 (bash,read,write,edit,glob,grep,web_fetch,web_search), "
            f"managed-agents-2026-04-01"
        ),
        "pricing_file": PRICING_FILE,
        "bench_git_sha": sha,
        "bench_git_dirty": dirty,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, default=str))

    pricing_table = load_pricing_table(PRICING_FILE)
    latest = _latest_attempts(_read_jsonl(tasks_path))

    work: list[tuple[GaiaTask, int]] = []
    for task in subset:
        for attempt in range(1, settings.attempts + 1):
            if (task.task_id, attempt) not in latest:
                work.append((task, attempt))

    client = anthropic.AsyncAnthropic()
    agent_id = await _ensure_agent(client, settings.effort)

    try:
        budget_hit = asyncio.Event()
        cost_lock = asyncio.Lock()
        file_lock = asyncio.Lock()
        sem = asyncio.Semaphore(settings.concurrency)
        cost_spent = sum(
            float(r["cost"]["total"]) for r in latest.values()
            if r.get("cost") and r["cost"].get("total") is not None
        )

        async def write_row(task: GaiaTask, attempt: int, fields: dict) -> None:
            nonlocal cost_spent
            row = {
                "task_id": task.task_id, "level": task.level, "attempt": attempt,
                "status": "bench_error", "extracted_answer": None, "extracted_by": None,
                "correct": False, "correct_verified": False, "in_verified": task.verified,
                "has_attachment": task.file_path is not None,
                "attachment_type": task.file_path.suffix.lower() if task.file_path else None,
                "cost": None, "cost_fixed": None, "t_total": None, "t_result": None, "error": None,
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
            mark = "OK" if row.get("correct") else ("--" if row["status"] == "success" else row["status"])
            print(f"[{mark}] {task.task_id} attempt={attempt} status={row['status']} t={row.get('t_total')}s", flush=True)

        async def process(task: GaiaTask, attempt: int) -> None:
            async with sem:
                if budget_hit.is_set():
                    return
                t0 = time.monotonic()
                events_path = events_dir / f"{task.task_id}_a{attempt}.jsonl"
                try:
                    raw = await _one_attempt(client, agent_id, task, settings.timeout_s, events_path)
                except asyncio.TimeoutError:
                    await write_row(task, attempt, {
                        "status": "timeout", "error": f"timed out after {settings.timeout_s}s",
                        "t_total": round(time.monotonic() - t0, 3),
                    })
                    return
                except Exception as e:
                    await write_row(task, attempt, {
                        "status": "infra_error", "error": f"{type(e).__name__}: {str(e)[:300]}",
                        "t_total": round(time.monotonic() - t0, 3),
                    })
                    return

                t_total = round(time.monotonic() - t0, 3)
                try:
                    extracted_answer, extracted_by = extract_answer(raw["reply"])
                    correct = score(extracted_answer, task.gold) if raw["reply"] else False
                    correct_verified = (
                        score(extracted_answer, task.gold_verified) if raw["reply"] and task.verified else False
                    )
                    usage_raw = raw["usage"]
                    cost_fields = _cost_fields_from_usage(usage_raw)
                    usd_fixed = fixed_cost(cost_fields, MODEL_LABEL, pricing_table)
                    list_cost = usage_raw.get("list_cost")
                    live_total = (
                        float(list_cost["amount"]) / 100.0
                        if list_cost and list_cost.get("amount") is not None else None
                    )
                    cost = {
                        **cost_fields,
                        "total": live_total,
                        "active_seconds": usage_raw.get("active_seconds"),
                    }

                    await write_row(task, attempt, {
                        "status": "success" if raw["reply"] else "agent_error",
                        "extracted_answer": extracted_answer, "extracted_by": extracted_by,
                        "correct": correct, "correct_verified": correct_verified,
                        "cost": cost, "cost_fixed": usd_fixed, "t_total": t_total, "t_result": t_total,
                        "n_events": raw["n_events"], "stop_reason": raw["stop_reason"],
                    })
                except Exception as e:
                    await write_row(task, attempt, {
                        "status": "bench_error", "error": f"{type(e).__name__}: {str(e)[:300]}",
                        "t_total": t_total,
                    })

        try:
            await asyncio.gather(*(process(task, attempt) for task, attempt in work))
        except asyncio.CancelledError:
            metadata["status"] = "interrupted"
            metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
            metadata_path.write_text(json.dumps(metadata, indent=2, default=str))
            raise

        metadata["status"] = "stopped_budget" if budget_hit.is_set() else "completed"
        metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
        metadata_path.write_text(json.dumps(metadata, indent=2, default=str))
        return run_dir
    finally:
        try:
            await client.beta.agents.archive(agent_id, betas=BETAS)
        except Exception:
            pass
        await client.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", default="smoke")
    parser.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--label", default="dev")
    parser.add_argument("--max-cost", type=float, default=20.0)
    parser.add_argument("--resume", default=None, help="path to an existing run dir; only missing task/attempt pairs are run")
    args = parser.parse_args()

    tasks = load_tasks()
    subset = load_subset(args.subset, tasks)
    settings = Settings(
        subset=args.subset, effort=args.effort, attempts=args.attempts,
        concurrency=args.concurrency, timeout_s=args.timeout, label=args.label,
        max_cost_usd=args.max_cost,
    )
    run_dir = asyncio.run(run(settings, subset, run_dir=Path(args.resume) if args.resume else None))
    print(f"wrote {run_dir}")


if __name__ == "__main__":
    main()
