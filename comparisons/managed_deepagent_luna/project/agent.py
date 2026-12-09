"""Managed Deep Agent variant defined once and served by `mda dev`'s  local LangGraph Platform server, 
invoked per-task over HTTP via langgraph_sdk
"""
from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from pathlib import Path

from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.runtime import get_runtime
from managed_deepagents import define_deep_agent

_MAX_OUTPUT = 200_000
_TEXT_EXTS = {".txt", ".md", ".csv", ".json", ".py", ".html", ".xml", ".tsv"}
_READ_LIMIT = 200_000
_SENSITIVE_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD")


@dataclass
class Context:
    sandbox_dir: str = "/tmp/mda-luna-default-sandbox"


def _scrubbed_env() -> dict:
    return {k: v for k, v in os.environ.items() if not any(m in k.upper() for m in _SENSITIVE_MARKERS)}


@tool
async def python_exec(code: str) -> str:
    """Run Python code in a sandboxed working directory that also holds any
    attached file for this task."""
    import sys

    sandbox_dir = Path(get_runtime(Context).context.sandbox_dir)
    sandbox_dir.mkdir(parents=True, exist_ok=True)
    try:
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-c", code,
            cwd=sandbox_dir,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=_scrubbed_env(),
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=60)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            return "ERROR: execution timed out after 60s"
    except Exception as e:
        return f"ERROR: failed to launch: {type(e).__name__}: {e}"
    stdout = stdout_b.decode(errors="replace")
    stderr = stderr_b.decode(errors="replace")
    out = stdout + (("\nSTDERR:\n" + stderr) if stderr else "")
    if len(out) > _MAX_OUTPUT:
        out = out[:_MAX_OUTPUT] + "\n...[truncated]"
    return out or "(no output)"


@tool
async def read_file(name: str) -> str:
    """Read a file by name from this task's sandbox directory. """
    sandbox_dir = Path(get_runtime(Context).context.sandbox_dir)
    safe_name = Path(name).name
    path = sandbox_dir / safe_name

    def _read() -> str | None:
        if not path.exists():
            return None
        if path.suffix.lower() in _TEXT_EXTS and path.stat().st_size <= _READ_LIMIT:
            return path.read_text(encoding="utf-8", errors="replace")
        return (
            f"{safe_name!r} is {path.stat().st_size} bytes, type {path.suffix or 'unknown'}. "
            f"Not auto-read (binary or too large). Absolute path: {path}. "
            "Use python_exec to open/parse it with an appropriate library."
        )

    if not path.exists():
        existing = ", ".join(p.name for p in sandbox_dir.iterdir()) if sandbox_dir.exists() else ""
        existing = existing or "(empty)"
        return f"ERROR: no file named {safe_name!r} in the sandbox. Files present: {existing}"
    try:
        result = await asyncio.to_thread(_read)
    except Exception as e:
        return f"ERROR reading {safe_name!r}: {type(e).__name__}: {e}"
    return result


@tool
async def web_search(query: str) -> str:
    """Search the web and return the top results (title, url, short snippet)."""
    tavily_api_key = os.environ.get("TAVILY_API_KEY")
    if not tavily_api_key:
        return "ERROR: no Tavily API key configured; web search is unavailable."
    from tavily import AsyncTavilyClient

    client = AsyncTavilyClient(api_key=tavily_api_key)
    try:
        res = await client.search(query=query, max_results=5)
    except Exception as e:
        return f"ERROR: search failed: {type(e).__name__}: {e}"
    lines = []
    for r in res.get("results", []):
        lines.append(f"- {r.get('title')}\n  {r.get('url')}\n  {r.get('content', '')[:3000]}")
    return "\n".join(lines) or "(no results)"


model = ChatOpenAI(
    model="gpt-6-luna",
    reasoning={"effort": os.environ.get("MDA_LUNA_EFFORT", "high")},
    use_responses_api=True,
    api_key=os.environ["OPENAI_API_KEY"],
)

agent = define_deep_agent(
    name="managed-deepagent-luna",
    model=model,
    tools=[python_exec, read_file, web_search],
    context_schema=Context,
)
