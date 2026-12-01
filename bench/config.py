"""Run settings: CLI option > env var / .env > built-in default."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


EFFORT_LABELS = {"high": "High", "xhigh": "XHigh"}
VALID_EFFORTS = tuple(EFFORT_LABELS)
MODEL_ALIASES = {"gpt-6-luna": "GPT-6 Luna"}

KNOWN_AGENTS = {
    ("GPT-6 Luna", "high"): "bench-luna-high",  
}

_LABEL_RE = re.compile(r"[A-Za-z0-9._-]{1,64}")


class SettingsError(ValueError):
    pass


@dataclass(frozen=True)
class Settings:
    base_url: str = "https://ds.cominty.com"
    model: str = "GPT-6 Luna"               # catalog display name 
    reasoning_effort: str = "high"           # high | xhigh
    agent_name: str | None = None            # None -> known agent, else derived from (model, effort)
    concurrency: int = 3                     # 2..5
    subset: str = "smoke"                    # full | smoke | path to a task-id file
    attempts: int = 1
    label: str = "dev"
    timeout_s: int = 900
    idle_timeout_s: float = 90            # stream-stall watchdog, see bench.client.run_task
    drain_timeout_s: float = 60           # post-cancel drain wait after a genuine timeout
    max_cost_usd: float = 20.0
    harness_version: str = "unknown"
    pricing: str = "pricing/2026-11.toml"


def _env(name: str) -> str | None:
    v = os.environ.get(name)
    return v if v else None


def load_settings(
    *,
    base_url: str | None = None,
    model: str | None = None,
    reasoning_effort: str | None = None,
    agent_name: str | None = None,
    concurrency: int | None = None,
    subset: str | None = None,
    attempts: int | None = None,
    label: str | None = None,
    timeout_s: int | None = None,
    idle_timeout_s: float | None = None,
    drain_timeout_s: float | None = None,
    max_cost_usd: float | None = None,
    harness_version: str | None = None,
    pricing: str | None = None,
) -> Settings:
    """CLI kwargs (non-None) > COMINTY_* env vars / .env > Settings defaults.

    Only base_url, model and reasoning_effort have an env-var layer
    everything else is CLI-or-default.
    """
    defaults = Settings()
    raw_model = (model or _env("COMINTY_MODEL") or defaults.model).strip()
    s = Settings(
        base_url=base_url or _env("COMINTY_BASE_URL") or defaults.base_url,
        model=MODEL_ALIASES.get(raw_model.lower(), raw_model),
        reasoning_effort=(reasoning_effort or _env("COMINTY_REASONING_EFFORT") or defaults.reasoning_effort).lower(),
        agent_name=agent_name or _env("COMINTY_AGENT_NAME") or defaults.agent_name,
        concurrency=concurrency if concurrency is not None else defaults.concurrency,
        subset=subset or defaults.subset,
        attempts=attempts if attempts is not None else defaults.attempts,
        label=label or defaults.label,
        timeout_s=timeout_s if timeout_s is not None else defaults.timeout_s,
        idle_timeout_s=idle_timeout_s if idle_timeout_s is not None else defaults.idle_timeout_s,
        drain_timeout_s=drain_timeout_s if drain_timeout_s is not None else defaults.drain_timeout_s,
        max_cost_usd=max_cost_usd if max_cost_usd is not None else defaults.max_cost_usd,
        harness_version=harness_version or defaults.harness_version,
        pricing=pricing or defaults.pricing,
    )
    _validate(s)
    return s


def _validate(s: Settings) -> None:
    if s.reasoning_effort not in VALID_EFFORTS:
        raise SettingsError(
            f"reasoning_effort must be one of {VALID_EFFORTS} (got {s.reasoning_effort!r}); "
            "'max' is rejected on purpose, it is too slow for repeated runs"
        )
    if not (2 <= s.concurrency <= 5):
        raise SettingsError(f"concurrency must be between 2 and 5 (got {s.concurrency})")
    if s.attempts < 1:
        raise SettingsError(f"attempts must be >= 1 (got {s.attempts})")
    if s.timeout_s <= 0:
        raise SettingsError(f"timeout_s must be > 0 (got {s.timeout_s})")
    if s.idle_timeout_s <= 0:
        raise SettingsError(f"idle_timeout_s must be > 0 (got {s.idle_timeout_s})")
    if s.drain_timeout_s <= 0:
        raise SettingsError(f"drain_timeout_s must be > 0 (got {s.drain_timeout_s})")
    if s.idle_timeout_s > s.timeout_s:
        raise SettingsError(
            f"idle_timeout_s ({s.idle_timeout_s}) cannot exceed timeout_s ({s.timeout_s})"
        )
    if s.max_cost_usd <= 0:
        raise SettingsError(f"max_cost_usd must be > 0 (got {s.max_cost_usd})")
    if not _LABEL_RE.fullmatch(s.label):
        raise SettingsError(f"label must match [A-Za-z0-9._-]{{1,64}} (got {s.label!r}); it ends up in a folder name")


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def model_name(s: Settings) -> str:
    """Catalog display string resolved by bench.client.resolve_model_id, e.g. 'GPT-6 Luna (High)'."""
    return f"{s.model} ({EFFORT_LABELS[s.reasoning_effort]})"


def resolved_agent_name(s: Settings) -> str:
    """Agent to run against: explicit override > known agent (reused, never duplicated)
    > derived from (model, effort), so --reasoning-effort xhigh never silently reuses
    the 'high' agent."""
    return (
        s.agent_name
        or KNOWN_AGENTS.get((s.model, s.reasoning_effort))
        or f"bench-{_slug(s.model)}-{s.reasoning_effort}"
    )
