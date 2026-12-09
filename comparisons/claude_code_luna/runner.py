"""Run GAIA against GPT-6 Luna inside Claude Code (`claude -p`), routed through a
local LiteLLM proxy that translates Claude Code's Anthropic-shaped requests into
OpenAI Responses API calls to Luna .
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import httpx
from dotenv import load_dotenv

from bench.gaia import GaiaTask, build_prompt, extract_answer, load_subset, load_tasks
from bench.pricing import fixed_cost, load_pricing_table
from bench.scoring import score

MODEL_LABEL = "GPT-6 Luna (High)"  # same string bench/config.py uses -- keeps the model fixed across harnesses
PRICING_FILE = "pricing/2026-11-openai-direct.toml"
HARNESS_DIR = Path(__file__).parent
_SENSITIVE_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD")


def _litellm_config_yaml(effort: str) -> str:
    """The proxy config `claude -p` is routed through, with `--effort` baked in.

    Generated fresh per run (not read from a static checked-in file) so that
    `--effort xhigh` actually changes what the proxy sends upstream -- a static
    config here previously hardcoded `reasoning_effort: high` regardless of
    what was requested, silently ignoring the flag while metadata.json kept
    recording whatever effort was asked for."""
    return (
        "model_list:\n"
        "  - model_name: gpt-6-luna\n"
        "    litellm_params:\n"
        "      model: openai/gpt-6-luna\n"
        "      api_key: os.environ/OPENAI_API_KEY_LUNA\n"
        f"      reasoning_effort: {effort}\n"
    )
_ALLOWED_TOOLS = "Bash Read"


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


def _claude_version() -> str:
    try:
        return subprocess.run(
            ["claude", "--version"], capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()
    except Exception:
        return "unknown"


def _scrubbed_env() -> dict:
    return {k: v for k, v in os.environ.items() if not any(m in k.upper() for m in _SENSITIVE_MARKERS)}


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


def _parse_result(raw_stdout: str) -> dict | None:
    """claude -p --output-format json prints one JSON object with the final
    result """
    for line in raw_stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("type") == "result":
            return obj
    return None


def _usage_totals(result: dict) -> dict:
    """The top-level `usage` on the final "result" event is only the LAST
    assistant turn, not the session total """
    model_usage = (result.get("modelUsage") or {}).get("gpt-6-luna")
    if model_usage:
        fresh = model_usage.get("inputTokens", 0) or 0
        cache_write = model_usage.get("cacheCreationInputTokens", 0) or 0
        cache_read = model_usage.get("cacheReadInputTokens", 0) or 0
        output_tokens = model_usage.get("outputTokens", 0) or 0
        reasoning_tokens = model_usage.get("thinkingTokens", 0) or 0
    else:
        u = result.get("usage") or {}
        fresh = u.get("input_tokens", 0) or 0
        cache_write = u.get("cache_creation_input_tokens", 0) or 0
        cache_read = u.get("cache_read_input_tokens", 0) or 0
        output_tokens = u.get("output_tokens", 0) or 0
        reasoning_tokens = (u.get("output_tokens_details") or {}).get("thinking_tokens", 0) or 0
    return {
        "input_tokens": fresh + cache_write + cache_read,
        "cached_tokens": cache_read,
        "cache_write_tokens": cache_write,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
    }


@dataclass
class Settings:
    subset: str = "smoke"
    effort: str = "high"
    attempts: int = 1
    concurrency: int = 8
    timeout_s: float = 900  
    label: str = "dev"
    max_cost_usd: float = 20.0
    litellm_port: int = 4100


async def _wait_for_proxy(base_url: str, timeout_s: float = 120) -> None:
    deadline = time.monotonic() + timeout_s
    async with httpx.AsyncClient() as http:
        while time.monotonic() < deadline:
            try:
                r = await http.get(f"{base_url}/health/readiness", timeout=5)
                if r.status_code == 200:
                    return
            except Exception:
                pass
            await asyncio.sleep(1)
    raise RuntimeError(f"LiteLLM proxy did not become healthy within {timeout_s}s")


async def _one_attempt(
    task: GaiaTask, auth_token: str, base_url: str,
    sandbox_dir: Path, config_dir: Path, timeout_s: float, events_path: Path,
) -> dict:
    prompt = build_prompt(task)
    if task.file_path is not None and task.file_path.exists():
        shutil.copy2(task.file_path, sandbox_dir / task.file_path.name)

    env = _scrubbed_env()
    env.pop("ANTHROPIC_API_KEY", None)
    env["ANTHROPIC_BASE_URL"] = base_url
    env["ANTHROPIC_AUTH_TOKEN"] = auth_token
    env["ANTHROPIC_MODEL"] = "gpt-6-luna"
    env["CLAUDE_CONFIG_DIR"] = str(config_dir)

    cmd = [
        "claude", "-p", prompt,
        "--output-format", "stream-json", "--verbose",
        "--permission-mode", "bypassPermissions",
        "--allowedTools", _ALLOWED_TOOLS,
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=sandbox_dir,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        raise TimeoutError(f"claude -p timed out after {timeout_s}s")

    events_path.write_bytes(stdout_b)

    result = _parse_result(stdout_b.decode(errors="replace"))
    if result is None:
        detail = stderr_b.decode(errors="replace")[:300] or "no result object in stdout"
        raise RuntimeError(detail)
    if result.get("is_error"):
        raise RuntimeError(str(result.get("result"))[:300])

    return {
        "reply": result.get("result") or "",
        "usage": _usage_totals(result),
        "n_turns": result.get("num_turns"),
    }


async def run(settings: Settings, subset: list[GaiaTask], run_dir: Path | None = None) -> Path:
    load_dotenv()
    openai_key_luna = os.environ["OPENAI_API_KEY_LUNA"]

    if run_dir is None:
        run_dir = Path("runs") / f"claude-code-luna-{_now_ts()}-{settings.label}"
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = run_dir / "metadata.json"
    tasks_path = run_dir / "tasks.jsonl"
    events_dir = run_dir / "events"
    events_dir.mkdir(parents=True, exist_ok=True)

    sha, dirty = _git_info()
    metadata = {
        "benchmark": "gaia-2023-validation",
        "harness": "claude-code-luna",
        "run_id": run_dir.name,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "finished_at": None,
        "status": "running",
        "base_url": f"http://127.0.0.1:{settings.litellm_port}",
        "model": MODEL_LABEL,
        "reasoning_effort": settings.effort,
        "subset": settings.subset,
        "n_tasks": len(subset),
        "attempts": settings.attempts,
        "concurrency": settings.concurrency,
        "timeout_s": settings.timeout_s,
        "max_cost_usd": settings.max_cost_usd,
        "label": settings.label,
        "harness_version": f"claude code {_claude_version()} via LiteLLM proxy (openai/gpt-6-luna), native WebSearch/WebFetch",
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

    scratch_dir = Path(tempfile.mkdtemp(prefix="claude-code-luna-run-"))
    auth_token = f"sk-bench-{secrets.token_hex(8)}"
    base_url = f"http://127.0.0.1:{settings.litellm_port}"
    proxy_log = run_dir / "litellm_proxy.log"

    litellm_config_path = scratch_dir / "litellm_config.yaml"
    litellm_config_path.write_text(_litellm_config_yaml(settings.effort))

    proxy_env = {**os.environ, "OPENAI_API_KEY_LUNA": openai_key_luna, "LITELLM_MASTER_KEY": auth_token}
    proxy_proc = subprocess.Popen(
        ["uv", "run", "--with", "litellm[proxy]", "litellm", "--config", str(litellm_config_path), "--port", str(settings.litellm_port)],
        stdout=open(proxy_log, "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
        env=proxy_env, start_new_session=True,
    )
    try:
        await _wait_for_proxy(base_url)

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
                sandbox_dir = Path(tempfile.mkdtemp(prefix=f"claude-code-luna-{task.task_id}-"))
                config_dir = Path(tempfile.mkdtemp(prefix=f"claude-code-luna-cfg-{task.task_id}-"))
                events_path = events_dir / f"{task.task_id}-{attempt}.jsonl"
                try:
                    try:
                        raw = await _one_attempt(
                            task, auth_token, base_url, sandbox_dir, config_dir,
                            settings.timeout_s, events_path,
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
                    shutil.rmtree(config_dir, ignore_errors=True)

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
                        "reasoning_tokens": usage["reasoning_tokens"], "n_turns": raw["n_turns"],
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
        proxy_proc.terminate()
        try:
            proxy_proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proxy_proc.kill()
        shutil.rmtree(scratch_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", default="smoke")
    parser.add_argument("--effort", default="high", choices=["high", "xhigh"])
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--label", default="dev")
    parser.add_argument("--max-cost", type=float, default=20.0)
    parser.add_argument("--litellm-port", type=int, default=4100)
    parser.add_argument("--resume", default=None, help="path to an existing run dir; only missing task/attempt pairs are run")
    args = parser.parse_args()

    tasks = load_tasks()
    subset = load_subset(args.subset, tasks)
    settings = Settings(
        subset=args.subset, effort=args.effort, attempts=args.attempts,
        concurrency=args.concurrency, timeout_s=args.timeout, label=args.label,
        max_cost_usd=args.max_cost, litellm_port=args.litellm_port,
    )
    run_dir = asyncio.run(run(settings, subset, run_dir=Path(args.resume) if args.resume else None))
    print(f"wrote {run_dir}")


if __name__ == "__main__":
    main()
