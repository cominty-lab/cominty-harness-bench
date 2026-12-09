"""inv report / inv compare: Rich tables summarizing one run, or the deltas between two."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from rich.console import Console
from rich.table import Table

from bench.stats import EXCLUDED_STATUSES, paired_delta, summarize

_console = Console()


def load_run(run_dir: str | Path) -> tuple[dict, list[dict]]:
    run_dir = Path(run_dir)
    metadata = json.loads((run_dir / "metadata.json").read_text())
    rows: list[dict] = []
    tasks_path = run_dir / "tasks.jsonl"
    if tasks_path.exists():
        with open(tasks_path) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return metadata, rows


def _fmt_ci(d: dict) -> str:
    if d["n_tasks"] == 0 or d["mean"] != d["mean"]:  
        return "n/a"
    return f"{d['mean']:.1%} [{d['ci_lo']:.1%}, {d['ci_hi']:.1%}] (n={d['n_tasks']})"


def _fmt_num(x: float, spec: str = ".4f") -> str:
    return "n/a" if x != x else format(x, spec)  


def _attachment_table(rows: list[dict]) -> Table:
    by_type: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in rows:
        t = r.get("attachment_type") or "none"
        counts = by_type[t]
        counts["n"] += 1
        if r.get("correct"):
            counts["success"] += 1
        if r.get("status") == "bench_error":
            counts["bench_error"] += 1
        if r.get("status") == "infra_error":
            counts["infra_error"] += 1

    table = Table(title="Coverage by attachment type")
    table.add_column("Type")
    table.add_column("n")
    table.add_column("Success")
    table.add_column("bench_error")
    table.add_column("infra_error")
    for t, counts in sorted(by_type.items()):
        table.add_row(t, str(counts["n"]), str(counts["success"]), str(counts["bench_error"]), str(counts["infra_error"]))
    return table


def print_report(
    run_dir: str | Path, failures: int = 10, tasks: dict | None = None, console: Console | None = None
) -> None:
    console = console or _console
    metadata, rows = load_run(run_dir)
    attempts = metadata.get("attempts", 1)
    s = summarize(rows, tasks, attempts=attempts)

    console.print(f"[bold]Run[/bold] {metadata.get('run_id', str(run_dir))}")
    console.print(
        f"  base_url={metadata.get('base_url')}  model={metadata.get('model')}  "
        f"subset={metadata.get('subset')}  attempts={metadata.get('attempts')}  "
        f"label={metadata.get('label')}  status={metadata.get('status')}  "
        f"agent_id={metadata.get('agent_id')}  canary_input_tokens={metadata.get('canary_input_tokens')}"
    )

    score_table = Table(title="Score")
    score_table.add_column("Metric")
    score_table.add_column("Value")
    score_table.add_row("All tasks", _fmt_ci(s["score"]))
    score_table.add_row("GAIA-Verified", _fmt_ci(s["score_verified"]))
    for level, d in sorted(s["per_level"].items()):
        score_table.add_row(f"  Level {level}", _fmt_ci(d))
    score_table.add_row(f"pass@{s['k']}", _fmt_num(s["pass_at_k"], ".1%"))
    score_table.add_row(f"pass^{s['k']}", _fmt_num(s["pass_hat_k"], ".1%"))
    console.print(score_table)

    health_table = Table(title="Health")
    health_table.add_column("Status")
    health_table.add_column("Count")
    for status, count in sorted(s["status_counts"].items()):
        health_table.add_row(status, str(count))
    console.print(health_table)
    n_bench_error = s["status_counts"].get("bench_error", 0)
    if n_bench_error:
        console.print(
            f"[yellow]{n_bench_error} bench_error attempt(s) -- our own side failed to deliver "
            "these; no baseline should be accepted while this is nonzero.[/yellow]"
        )
    n_recovered = sum(1 for r in rows if r.get("recovered_via_poll"))
    if n_recovered:
        console.print(
            f"[yellow]{n_recovered} attempt(s) recovered via threads.get() after the live "
            "stream stalled past its real completion -- the SDK/platform gap this works "
            "around, not an agent or bench failure.[/yellow]"
        )

    cost_table = Table(title="Cost / time per attempt")
    cost_table.add_column("Metric")
    cost_table.add_column("Cost (USD)")
    cost_table.add_column("Time total (s)")
    cost_table.add_column("Time to result (s)")
    cost_table.add_row("Total", _fmt_num(s["cost"]["total"]), "-", "-")
    cost_table.add_row("Mean", _fmt_num(s["cost"]["mean"]), _fmt_num(s["time"]["mean"], ".1f"), _fmt_num(s["time_to_result"]["mean"], ".1f"))
    cost_table.add_row("Median", _fmt_num(s["cost"]["median"]), _fmt_num(s["time"]["median"], ".1f"), _fmt_num(s["time_to_result"]["median"], ".1f"))
    console.print(cost_table)

    if s["cost_fixed"]["n"] and s["cost"]["total"]:
        ratio = s["cost_fixed"]["total"] / s["cost"]["total"]
        console.print(f"cost_fixed / cost.total ratio: {ratio:.3f} (should be ~1.00; n={s['cost_fixed']['n']})")

    n_success = sum(1 for r in rows if r.get("correct"))
    # cost["total"] is never NaN (_summary_stats defaults it to 0.0, not nan, when
    # empty) -- only mean/median can be; n_success alone is the real guard here.
    if n_success:
        console.print(f"Cost per success: {s['cost']['total'] / n_success:.4f} USD (n_success={n_success})")

    console.print(_attachment_table(rows))

    failed = [r for r in rows if r.get("status") not in EXCLUDED_STATUSES and not r.get("correct")]
    if failed:
        n_show = min(failures, len(failed))
        failures_table = Table(title=f"First {n_show} of {len(failed)} failures")
        failures_table.add_column("task_id")
        failures_table.add_column("level")
        failures_table.add_column("status")
        failures_table.add_column("extracted_by")
        failures_table.add_column("answer")
        for r in failed[:failures]:
            failures_table.add_row(
                r.get("task_id", ""),
                str(r.get("level", "")),
                r.get("status", ""),
                r.get("extracted_by", ""),
                str(r.get("extracted_answer"))[:40],
            )
        console.print(failures_table)


def print_compare(run_a: str | Path, run_b: str | Path, console: Console | None = None) -> None:
    console = console or _console
    meta_a, rows_a = load_run(run_a)
    meta_b, rows_b = load_run(run_b)

    console.print(f"[bold]A[/bold] = {meta_a.get('run_id', str(run_a))}")
    console.print(f"[bold]B[/bold] = {meta_b.get('run_id', str(run_b))}")

    tracked_fields = (
        "base_url", "model", "subset", "attempts", "harness_version", "label",
        "agent_id", "canary_input_tokens", "idle_timeout_s", "drain_timeout_s",
        "timeout_s", "pricing_file",
    )
    diffs = {k: (meta_a.get(k), meta_b.get(k)) for k in tracked_fields if meta_a.get(k) != meta_b.get(k)}
    if diffs:
        diff_table = Table(title="Settings that differ")
        diff_table.add_column("Field")
        diff_table.add_column("A")
        diff_table.add_column("B")
        for k, (va, vb) in diffs.items():
            diff_table.add_row(k, str(va), str(vb))
        console.print(diff_table)
    else:
        console.print("[dim]No tracked metadata differences between A and B.[/dim]")

    delta, lo, hi, n_common = paired_delta(rows_a, rows_b, "correct")
    delta_table = Table(title="Score delta (B - A), paired on common tasks")
    delta_table.add_column("Delta")
    delta_table.add_column("95% CI")
    delta_table.add_column("n common tasks")
    if delta == delta:  # not nan
        delta_table.add_row(f"{delta:+.1%}", f"[{lo:+.1%}, {hi:+.1%}]", str(n_common))
    else:
        delta_table.add_row("n/a", "n/a", "0")
    console.print(delta_table)

    s_a = summarize(rows_a, attempts=meta_a.get("attempts", 1))
    s_b = summarize(rows_b, attempts=meta_b.get("attempts", 1))
    ct = Table(title="Cost / time per attempt")
    ct.add_column("Metric")
    ct.add_column("A")
    ct.add_column("B")
    ct.add_row("Mean cost (USD)", _fmt_num(s_a["cost"]["mean"]), _fmt_num(s_b["cost"]["mean"]))
    ct.add_row("Mean time (s)", _fmt_num(s_a["time"]["mean"], ".1f"), _fmt_num(s_b["time"]["mean"], ".1f"))
    console.print(ct)
