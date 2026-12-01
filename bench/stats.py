"""Score statistics: bootstrap confidence intervals, pass@k / pass^k, paired run deltas."""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Sequence

import numpy as np

EXCLUDED_STATUSES = {"infra_error", "bench_error"}


def task_means(rows: list[dict], field: str = "correct") -> dict[str, float]:
    """Per-task mean of `field` over its attempts, infra_error/bench_error attempts excluded."""
    by_task: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if r.get("status") in EXCLUDED_STATUSES:
            continue
        by_task[r["task_id"]].append(1.0 if r.get(field) else 0.0)
    return {task_id: sum(vals) / len(vals) for task_id, vals in by_task.items() if vals}


def bootstrap_ci(
    values: Sequence[float], n: int = 10_000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float, float]:
    """(mean, lo, hi) from n resamples of `values`, percentile method."""
    arr = np.asarray(list(values), dtype=float)
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    if len(arr) == 1:
        return float(arr[0]), float(arr[0]), float(arr[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n, len(arr)))
    resample_means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(resample_means, [alpha / 2, 1 - alpha / 2])
    return float(arr.mean()), float(lo), float(hi)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k (HumanEval/Codex): P[at least one of k attempts, sampled
    without replacement from n, succeeds], given c successes out of n."""
    if k > n:
        raise ValueError(f"k={k} cannot exceed n={n}")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def pass_hat_k(n: int, c: int, k: int) -> float:
    """Unbiased pass^k (tau-bench): P[all of k attempts, sampled without replacement
    from n, succeed], given c successes out of n."""
    if k > n:
        raise ValueError(f"k={k} cannot exceed n={n}")
    if c < k:
        return 0.0
    return math.comb(c, k) / math.comb(n, k)


def _ci_dict(values: Sequence[float]) -> dict:
    mean, lo, hi = bootstrap_ci(values) if values else (float("nan"), float("nan"), float("nan"))
    return {"mean": mean, "ci_lo": lo, "ci_hi": hi, "n_tasks": len(values)}


def paired_delta(
    rows_a: list[dict], rows_b: list[dict], field: str = "correct", n: int = 10_000, seed: int = 0
) -> tuple[float, float, float, int]:
    """Bootstrap CI on the per-task mean difference (b - a), restricted to tasks
    present in both runs. Returns (delta, lo, hi, n_common_tasks)."""
    means_a = task_means(rows_a, field)
    means_b = task_means(rows_b, field)
    common = sorted(set(means_a) & set(means_b))
    if not common:
        return float("nan"), float("nan"), float("nan"), 0
    diffs = [means_b[t] - means_a[t] for t in common]
    mean, lo, hi = bootstrap_ci(diffs, n=n, seed=seed)
    return mean, lo, hi, len(common)


def _summary_stats(values: list[float]) -> dict:
    if not values:
        return {"total": 0.0, "mean": float("nan"), "median": float("nan"), "n": 0}
    arr = np.asarray(values, dtype=float)
    return {"total": float(arr.sum()), "mean": float(arr.mean()), "median": float(np.median(arr)), "n": len(arr)}


def _pass_k(rows: list[dict], k: int) -> tuple[float, float]:
    """Mean pass@k and pass^k across tasks, each task's own (n, c) from its attempts
    (excluded statuses already filtered out of `rows` by the caller). k is capped to
    a task's own n -- a task with fewer attempts than k still contributes at k=n."""
    per_task: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # task_id -> [n, c]
    for r in rows:
        counts = per_task[r["task_id"]]
        counts[0] += 1
        if r.get("correct"):
            counts[1] += 1

    at_k_vals, hat_k_vals = [], []
    for n, c in per_task.values():
        if n < 1:
            continue
        task_k = min(k, n)
        at_k_vals.append(pass_at_k(n, c, task_k))
        hat_k_vals.append(pass_hat_k(n, c, task_k))

    at_k = float(np.mean(at_k_vals)) if at_k_vals else float("nan")
    hat_k = float(np.mean(hat_k_vals)) if hat_k_vals else float("nan")
    return at_k, hat_k


def summarize(rows: list[dict], tasks: dict | None = None, attempts: int = 1) -> dict:
    """Score (+CI) overall and on GAIA-Verified, per level, pass@k/pass^k (k=attempts),
    cost and time, health counts. `tasks` is only needed as a fallback for rows that
    predate the `level` field being written directly onto every row."""
    statuses: dict[str, int] = defaultdict(int)
    for r in rows:
        statuses[r.get("status", "unknown")] += 1
    statuses = dict(statuses)

    scored_rows = [r for r in rows if r.get("status") not in EXCLUDED_STATUSES]
    means = task_means(rows, "correct")
    score = _ci_dict(list(means.values()))

    verified_rows = [r for r in rows if r.get("in_verified")]
    vmeans = task_means(verified_rows, "correct_verified")
    score_verified = _ci_dict(list(vmeans.values()))

    per_level: dict[int, dict] = {}
    by_level: dict[int, list[dict]] = defaultdict(list)
    for r in scored_rows:
        level = r.get("level")
        if level is None and tasks:
            t = tasks.get(r["task_id"])
            level = t.level if t is not None else None
        if level is not None:
            by_level[level].append(r)
    for level, lrows in sorted(by_level.items()):
        lmeans = task_means(lrows, "correct")
        per_level[level] = _ci_dict(list(lmeans.values()))

    pass_at_k_mean, pass_hat_k_mean = _pass_k(scored_rows, attempts)

    costs = [
        float(r["cost"]["total"]) for r in scored_rows if r.get("cost") and r["cost"].get("total") is not None
    ]
    cost_fixed = [
        r["cost_fixed"] for r in scored_rows if r.get("cost_fixed") is not None
    ]
    t_totals = [r["t_total"] for r in scored_rows if r.get("t_total") is not None]
    t_results = [r["t_result"] for r in scored_rows if r.get("t_result") is not None]

    return {
        "n_attempts": len(rows),
        "status_counts": statuses,
        "score": score,
        "score_verified": score_verified,
        "per_level": per_level,
        "pass_at_k": pass_at_k_mean,
        "pass_hat_k": pass_hat_k_mean,
        "k": attempts,
        "cost": _summary_stats(costs),
        "cost_fixed": _summary_stats(cost_fixed),
        "time": _summary_stats(t_totals),
        "time_to_result": _summary_stats(t_results),
    }
