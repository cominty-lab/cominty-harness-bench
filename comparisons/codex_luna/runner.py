"""Run GAIA against GPT-6 Luna inside OpenAI's Codex CLI (`codex exec`) """
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from bench.gaia import GaiaTask, build_prompt, extract_answer, load_subset, load_tasks
from bench.pricing import fixed_cost, load_pricing_table
from bench.scoring import score

MODEL_LABEL = "GPT-6 Luna (High)"
PRICING_FILE = "pricing/2026-11-openai-direct.toml"
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp"}
_SENSITIVE_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD")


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


def _codex_version() -> str:
    try:
        return subprocess.run(
            ["codex", "--version"], capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()
    except Exception:
        return "unknown"


def _scrubbed_env(codex_api_key: str) -> dict:
    env = {k: v for k, v in os.environ.items() if not any(m in k.upper() for m in _SENSITIVE_MARKERS)}
    env["CODEX_API_KEY"] = codex_api_key
    return env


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


def _parse_events(raw_stdout: str) -> list[dict]:
    events = []
    for line in raw_stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(ev, dict):
            events.append(ev)
    return events


def _final_reply(events: list[dict]) -> str:
    reply = ""
    for ev in events:
        if ev.get("type") == "item.completed":
            item = ev.get("item") or {}
            if item.get("type") == "agent_message":
                text = item.get("text") or ""
                if text.strip():
                    reply = text
    return reply


def _usage_totals(events: list[dict]) -> dict:
    for ev in reversed(events):
        if ev.get("type") == "turn.completed":
            u = ev.get("usage") or {}
            return {
                "input_tokens": u.get("input_tokens", 0) or 0,
                "cached_tokens": u.get("cached_input_tokens", 0) or 0,
                "cache_write_tokens": u.get("cache_write_input_tokens", 0) or 0,
                "output_tokens": u.get("output_tokens", 0) or 0,
                "reasoning_tokens": u.get("reasoning_output_tokens", 0) or 0,
            }
    return {"input_tokens": 0, "cached_tokens": 0, "cache_write_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}


@dataclass
class Settings:
    subset: str = "smoke"
    effort: str = "high"
    attempts: int = 1
    concurrency: int = 8
    timeout_s: float = 900  
    label: str = "dev"
    max_cost_usd: float = 20.0


async def _one_attempt(
    task: GaiaTask, effort: str, codex_api_key: str, sandbox_dir: Path, timeout_s: float, events_path: Path | None
) -> dict:
    prompt = build_prompt(task)
    image_args: list[str] = []
    if task.file_path is not None and task.file_path.exists():
        dest = sandbox_dir / task.file_path.name
        shutil.copy2(task.file_path, dest)
        if dest.suffix.lower() in _IMAGE_EXTS:
            image_args = [f"--image={dest}"]

    cmd = [
        "codex", "exec", "--json",
        "--skip-git-repo-check",
        "--model", "gpt-6-luna",
        "-c", f"model_reasoning_effort={effort}",
        "-c", "sandbox_mode=workspace-write",
        "-c", "approval_policy=never",
        "-c", "web_search=live",
        *image_args,
        prompt,
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=sandbox_dir,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=_scrubbed_env(codex_api_key),
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        raise TimeoutError(f"codex exec timed out after {timeout_s}s")

    events = _parse_events(stdout_b.decode(errors="replace"))
    if events_path is not None:
        events_path.write_text("\n".join(json.dumps(ev, default=str) for ev in events))

    if proc.returncode != 0 or any(ev.get("type") == "turn.failed" for ev in events):
        detail = stderr_b.decode(errors="replace")[:300] or f"codex exec exited {proc.returncode}"
        raise RuntimeError(detail)

    return {
        "reply": _final_reply(events),
        "usage": _usage_totals(events),
        "n_messages": len(events),
    }


async def run(settings: Settings, subset: list[GaiaTask], run_dir: Path | None = None) -> Path:
    load_dotenv()
    codex_api_key = os.environ["OPENAI_API_KEY_LUNA"]

    if run_dir is None:
        run_dir = Path("runs") / f"codex-luna-{_now_ts()}-{settings.label}"
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = run_dir / "metadata.json"
    tasks_path = run_dir / "tasks.jsonl"

    sha, dirty = _git_info()
    metadata = {
        "benchmark": "gaia-2023-validation",
        "harness": "codex-luna",
        "run_id": run_dir.name,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "finished_at": None,
        "status": "running",
        "base_url": None,
        "model": MODEL_LABEL,
        "reasoning_effort": settings.effort,
        "subset": settings.subset,
        "n_tasks": len(subset),
        "attempts": settings.attempts,
        "concurrency": settings.concurrency,
        "timeout_s": settings.timeout_s,
        "max_cost_usd": settings.max_cost_usd,
        "label": settings.label,
        "harness_version": f"codex cli {_codex_version()} (native binary, --model gpt-6-luna)",
        "pricing_file": PRICING_FILE,
        "bench_git_sha": sha,
        "bench_git_dirty": dirty,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, default=str))

    events_dir = run_dir / "events"
    events_dir.mkdir(exist_ok=True)

    pricing_table = load_pricing_table(PRICING_FILE)
    latest = _latest_attempts(_read_jsonl(tasks_path))

    work: list[tuple[GaiaTask, int]] = []
    for task in subset:
        for attempt in range(1, settings.attempts + 1):
            if (task.task_id, attempt) not in latest:
                work.append((task, attempt))

    budget_hit = asyncio.Event()
    cost_lock = asyncio.Lock()
    file_lock = asyncio.Lock()
    sem = asyncio.Semaphore(settings.concurrency)
    cost_spent = sum(
        float(r["cost"]["total"]) for r in latest.values() if r.get("cost") and r["cost"].get("total") is not None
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
            sandbox_dir = Path(tempfile.mkdtemp(prefix=f"codex-luna-{task.task_id}-"))
            try:
                try:
                    raw = await _one_attempt(
                        task, settings.effort, codex_api_key, sandbox_dir, settings.timeout_s, events_path
                    )
                except TimeoutError as e:
                    await write_row(task, attempt, {
                        "status": "timeout", "error": str(e),
                        "t_total": round(time.monotonic() - t0, 3),
                    })
                    return
                except Exception as e:
                    await write_row(task, attempt, {
                        "status": "infra_error", "error": f"{type(e).__name__}: {str(e)[:300]}",
                        "t_total": round(time.monotonic() - t0, 3),
                    })
                    return
            finally:
                shutil.rmtree(sandbox_dir, ignore_errors=True)

            t_total = round(time.monotonic() - t0, 3)
            try:
                extracted_answer, extracted_by = extract_answer(raw["reply"])
                correct = score(extracted_answer, task.gold) if raw["reply"] else False
                correct_verified = (
                    score(extracted_answer, task.gold_verified) if raw["reply"] and task.verified else False
                )
                usage = raw["usage"]
                usd = fixed_cost(usage, MODEL_LABEL, pricing_table)
                cost = {**usage, "total": usd}

                await write_row(task, attempt, {
                    "status": "success" if raw["reply"] else "agent_error",
                    "extracted_answer": extracted_answer, "extracted_by": extracted_by,
                    "correct": correct, "correct_verified": correct_verified,
                    "cost": cost, "cost_fixed": usd, "t_total": t_total, "t_result": t_total,
                    "reasoning_tokens": usage["reasoning_tokens"], "n_messages": raw["n_messages"],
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", default="smoke")
    parser.add_argument("--effort", default="high", choices=["high", "xhigh"])
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=8)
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
