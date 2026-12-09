"""Run GAIA against GPT-6 Luna inside a Managed Deep Agent (LangChain's `mda` local
dev server)
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import mimetypes
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import httpx
from dotenv import load_dotenv
from langgraph_sdk import get_client

from bench.gaia import GaiaTask, build_prompt, extract_answer, load_subset, load_tasks
from bench.pricing import fixed_cost, load_pricing_table
from bench.scoring import score

MODEL_LABEL = "GPT-6 Luna (High)"
PRICING_FILE = "pricing/2026-11-openai-direct.toml"
PROJECT_DIR = Path(__file__).parent / "project"
GRAPH_ID = "managed-deepagent-luna"
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp"}


def _build_message_content(prompt: str, image_path: Path | None) -> str | list[dict]:
    if image_path is None or image_path.suffix.lower() not in _IMAGE_EXTS:
        return prompt
    mime = mimetypes.guess_type(str(image_path))[0] or "image/png"
    data = base64.b64encode(image_path.read_bytes()).decode()
    return [
        {"type": "text", "text": prompt},
        {"type": "image", "source_type": "base64", "data": data, "mime_type": mime},
    ]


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


def _message_text(msg: dict) -> str:
    content = msg.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
        return "\n".join(p for p in parts if p)
    return str(content)


def _final_reply(messages: list[dict]) -> str:
    for msg in reversed(messages):
        if msg.get("type") == "ai":
            text = _message_text(msg)
            if text.strip():
                return text
    return ""


def _usage_totals(messages: list[dict]) -> dict:
    """langchain_openai maps OpenAI's real cache_write_tokens into
    input_token_details["cache_creation"]."""
    input_tokens = cached_tokens = cache_write_tokens = output_tokens = reasoning_tokens = 0
    for msg in messages:
        um = msg.get("usage_metadata")
        if not um:
            continue
        input_tokens += um.get("input_tokens", 0) or 0
        output_tokens += um.get("output_tokens", 0) or 0
        details = um.get("input_token_details") or {}
        cached_tokens += details.get("cache_read", 0) or 0
        cache_write_tokens += details.get("cache_creation", 0) or 0
        reasoning_tokens += (um.get("output_token_details") or {}).get("reasoning", 0) or 0
    return {
        "input_tokens": input_tokens,
        "cached_tokens": cached_tokens,
        "cache_write_tokens": cache_write_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
    }


def _message_summary(msg: dict) -> dict:
    out = {"type": msg.get("type"), "text": _message_text(msg)}
    tool_calls = msg.get("tool_calls")
    if tool_calls:
        out["tool_calls"] = [{"name": tc.get("name"), "args": tc.get("args")} for tc in tool_calls]
    if msg.get("type") == "tool":
        out["tool_name"] = msg.get("name")
    return out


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


def _server_env(effort: str) -> dict:
    return {**os.environ, "MDA_LUNA_EFFORT": effort}


@dataclass
class Settings:
    subset: str = "smoke"
    effort: str = "high"
    attempts: int = 1
    concurrency: int = 3
    timeout_s: float = 900  
    label: str = "dev"
    max_cost_usd: float = 20.0
    mda_port: int = 2024


_REPLICA_FILES = ["agent.py", "instructions.md", "identity.py", "pyproject.toml", "uv.lock", ".env", ".gitignore"]


def _prepare_replica(index: int) -> Path:
    """Index 0 uses the real project dir; every other index gets its own copy so
    each `mda dev` instance builds into its own .mda/ dir """
    if index == 0:
        return PROJECT_DIR
    replica_dir = PROJECT_DIR.parent / f"project-replica-{index}"
    replica_dir.mkdir(exist_ok=True)
    for name in _REPLICA_FILES:
        src = PROJECT_DIR / name
        if src.exists():
            shutil.copy2(src, replica_dir / name)
    return replica_dir


async def _wait_for_server(base_url: str, timeout_s: float = 120) -> None:
    deadline = time.monotonic() + timeout_s
    async with httpx.AsyncClient() as http:
        while time.monotonic() < deadline:
            try:
                r = await http.get(f"{base_url}/ok", timeout=5)
                if r.status_code == 200:
                    return
            except Exception:
                pass
            await asyncio.sleep(1)
    raise RuntimeError(f"mda dev server did not become healthy within {timeout_s}s")


async def _one_attempt(
    client, task: GaiaTask, sandbox_dir: Path, timeout_s: float, events_path: Path | None
) -> dict:
    prompt = build_prompt(task)
    sandboxed_image_path = None
    if task.file_path is not None and task.file_path.exists():
        dest = sandbox_dir / task.file_path.name
        shutil.copy2(task.file_path, dest)
        if dest.suffix.lower() in _IMAGE_EXTS:
            sandboxed_image_path = dest
    content = _build_message_content(prompt, sandboxed_image_path)

    thread = await client.threads.create()
    messages: list[dict] = []
    written = 0
    if events_path is not None:
        events_path.write_text("")

    async def _stream():
        nonlocal messages, written
        async for chunk in client.runs.stream(
            thread["thread_id"],
            GRAPH_ID,
            input={"messages": [{"role": "user", "content": content}]},
            context={"sandbox_dir": str(sandbox_dir)},
            stream_mode="values",
        ):
            if chunk.event != "values":
                continue
            data = chunk.data
            if isinstance(data, dict) and "messages" in data:
                messages = data["messages"]
                if events_path is not None and len(messages) > written:
                    with open(events_path, "a") as fh:
                        for msg in messages[written:]:
                            fh.write(json.dumps(_message_summary(msg), default=str) + "\n")
                        fh.flush()
                    written = len(messages)

    await asyncio.wait_for(_stream(), timeout=timeout_s)
    return {
        "reply": _final_reply(messages),
        "usage": _usage_totals(messages),
        "n_messages": len(messages),
    }


async def run(settings: Settings, subset: list[GaiaTask], run_dir: Path | None = None) -> Path:
    load_dotenv(PROJECT_DIR / ".env")

    if run_dir is None:
        run_dir = Path("runs") / f"managed-deepagent-luna-{_now_ts()}-{settings.label}"
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = run_dir / "metadata.json"
    tasks_path = run_dir / "tasks.jsonl"

    sha, dirty = _git_info()
    metadata = {
        "benchmark": "gaia-2023-validation",
        "harness": "managed-deepagent-luna",
        "run_id": run_dir.name,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "finished_at": None,
        "status": "running",
        "base_url": f"http://127.0.0.1:{settings.mda_port}..{settings.mda_port + max(0, settings.concurrency - 1)}",
        "model": MODEL_LABEL,
        "reasoning_effort": settings.effort,
        "subset": settings.subset,
        "n_tasks": len(subset),
        "attempts": settings.attempts,
        "concurrency": settings.concurrency,
        "timeout_s": settings.timeout_s,
        "max_cost_usd": settings.max_cost_usd,
        "label": settings.label,
        "harness_version": "managed-deepagents (mda local dev server, not deployed)",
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

    n_servers = max(1, settings.concurrency)
    replica_dirs = [_prepare_replica(i) for i in range(n_servers)]
    server_procs: list[subprocess.Popen] = []
    clients = []
    try:
        for i, replica_dir in enumerate(replica_dirs):
            port = settings.mda_port + i
            server_log = run_dir / f"mda_dev_{i}.log"
            proc = subprocess.Popen(
                ["uv", "run", "mda", "dev", "--no-browser", "--no-reload", "--port", str(port)],
                cwd=replica_dir,
                stdout=open(server_log, "w"),
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                env=_server_env(settings.effort),
                start_new_session=True,
            )
            server_procs.append(proc)
        for i in range(n_servers):
            await _wait_for_server(f"http://127.0.0.1:{settings.mda_port + i}")
            clients.append(get_client(url=f"http://127.0.0.1:{settings.mda_port + i}", api_key="bench-local"))

        client_pool: asyncio.Queue = asyncio.Queue()
        for c in clients:
            client_pool.put_nowait(c)

        budget_hit = asyncio.Event()
        cost_lock = asyncio.Lock()
        file_lock = asyncio.Lock()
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
            if budget_hit.is_set():
                return
            client = await client_pool.get()
            try:
                t0 = time.monotonic()
                events_path = events_dir / f"{task.task_id}_a{attempt}.jsonl"
                sandbox_dir = Path(tempfile.mkdtemp(prefix=f"mda-luna-{task.task_id}-"))
                try:
                    raw = await _one_attempt(client, task, sandbox_dir, settings.timeout_s, events_path)
                except asyncio.TimeoutError:
                    await write_row(task, attempt, {
                        "status": "timeout", "error": f"no result after {settings.timeout_s}s",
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
            finally:
                client_pool.put_nowait(client)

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
        for proc in server_procs:
            proc.terminate()
        for proc in server_procs:
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", default="smoke")
    parser.add_argument("--effort", default="high", choices=["high", "xhigh"])
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--label", default="dev")
    parser.add_argument("--max-cost", type=float, default=20.0)
    parser.add_argument("--mda-port", type=int, default=2024)
    parser.add_argument("--resume", default=None, help="path to an existing run dir; only missing task/attempt pairs are run")
    args = parser.parse_args()

    tasks = load_tasks()
    subset = load_subset(args.subset, tasks)
    settings = Settings(
        subset=args.subset, effort=args.effort, attempts=args.attempts,
        concurrency=args.concurrency, timeout_s=args.timeout, label=args.label,
        max_cost_usd=args.max_cost, mda_port=args.mda_port,
    )
    run_dir = asyncio.run(run(settings, subset, run_dir=Path(args.resume) if args.resume else None))
    print(f"wrote {run_dir}")


if __name__ == "__main__":
    main()
