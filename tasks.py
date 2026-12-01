"""Invoke entry points: inv gaia / inv report / inv compare / inv download-gaia / inv test."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from invoke import task

from bench.config import SettingsError, load_settings


@task
def gaia(
    c,
    subset="smoke",
    attempts=1,
    concurrency=3,
    label="dev",
    base_url=None,
    model=None,
    reasoning_effort=None,
    agent_name=None,
    timeout=900,
    idle_timeout=90.0,
    drain_timeout=60.0,
    max_cost=20.0,
    harness_version="unknown",
    resume=None,
    retry_infra=False,
):
    """Run GAIA validation (or a fixed --subset) against a Cominty base URL."""
    from bench.gaia import load_subset, load_tasks
    from bench.runner import run

    try:
        settings = load_settings(
            base_url=base_url,
            model=model,
            reasoning_effort=reasoning_effort,
            agent_name=agent_name,
            concurrency=concurrency,
            subset=subset,
            attempts=attempts,
            label=label,
            timeout_s=timeout,
            idle_timeout_s=idle_timeout,
            drain_timeout_s=drain_timeout,
            max_cost_usd=max_cost,
            harness_version=harness_version,
        )
    except SettingsError as e:
        print(f"Invalid settings: {e}", file=sys.stderr)
        raise SystemExit(1)

    tasks = load_tasks()
    task_subset = load_subset(settings.subset, tasks)
    run_dir = Path(resume) if resume else None

    print(
        f"Running {len(task_subset)} GAIA task(s) x {settings.attempts} attempt(s) "
        f"against {settings.base_url}, model={settings.model} ({settings.reasoning_effort}), "
        f"concurrency={settings.concurrency}, label={settings.label!r}"
    )
    out_dir = asyncio.run(run(settings, task_subset, run_dir=run_dir, retry_infra=retry_infra))
    print(f"Run written to {out_dir}")


@task
def report(c, run_dir, failures=10):
    """Print a score / cost / time summary table for one run."""
    from bench.gaia import load_tasks
    from bench.report import print_report

    try:
        tasks = load_tasks()
    except FileNotFoundError:
        tasks = None  # per-level breakdown just won't be available
    print_report(run_dir, failures=failures, tasks=tasks)


@task(name="compare")
def compare_runs(c, run_a, run_b):
    """Print score / cost / time deltas between two runs."""
    from bench.report import print_compare

    print_compare(run_a, run_b)


@task(name="download-gaia")
def download_gaia(c):
    """Snapshot GAIA + GAIA-Verified from Hugging Face into data/ (needs HF_TOKEN)."""
    c.run(f"{sys.executable} scripts/download_gaia.py", pty=False)


@task(name="make-subsets")
def make_subsets(c):
    """Regenerate subsets/gaia-smoke.txt and subsets/gaia-dev30.txt from downloaded data."""
    c.run(f"{sys.executable} scripts/make_subsets.py", pty=False)


@task
def test(c):
    """Run the test suite (no network, no real GAIA content)."""
    c.run(f"{sys.executable} -m pytest", pty=False)
