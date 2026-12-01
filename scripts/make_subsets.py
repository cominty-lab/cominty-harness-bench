"""Regenerate subsets from the downloades GAIA data (run `inv download-gaia` first).

smoke: deliberately engineered for coverage, not random to
exercise the pipeline across multiple levels and both attachment and non-attachment t
asks

dev30: a genuine seeded random sample, its job is to measure run-to-run variance
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench.gaia import GaiaTask, load_tasks  # noqa: E402

SMOKE_PER_LEVEL = {1: 4, 2: 4, 3: 2}
DEV30_N = 30
DEV30_SEED = 0


def make_smoke(tasks: dict[str, GaiaTask], per_level: dict[int, int] = SMOKE_PER_LEVEL) -> list[str]:
    """4 L1 / 4 L2 / 2 L3 by default, alternating attachment / no-attachment within
    each level so a 10-task smoke run still exercises both code paths."""
    by_level: dict[int, list[GaiaTask]] = {}
    for t in sorted(tasks.values(), key=lambda t: t.task_id):
        by_level.setdefault(t.level, []).append(t)

    def pick(ts: list[GaiaTask], n: int) -> list[GaiaTask]:
        with_file = [t for t in ts if t.file_path]
        without = [t for t in ts if not t.file_path]
        out: list[GaiaTask] = []
        i = j = 0
        while len(out) < n and (i < len(with_file) or j < len(without)):
            if i < len(with_file):
                out.append(with_file[i])
                i += 1
            if len(out) < n and j < len(without):
                out.append(without[j])
                j += 1
        return out[:n]

    picks: list[GaiaTask] = []
    for level, n in per_level.items():
        picks += pick(by_level.get(level, []), n)
    return [t.task_id for t in picks]


def make_dev30(tasks: dict[str, GaiaTask], seed: int = DEV30_SEED, n: int = DEV30_N) -> list[str]:
    """Uniform random sample without replacement, no stratification -- imposing
    coverage structure here would bias the variance measurement this subset is for."""
    ids = sorted(tasks.keys())
    rng = random.Random(seed)
    sample = rng.sample(ids, n)
    sample.sort()
    return sample


def _write_subset(path: Path, ids: list[str], header: str) -> None:
    path.write_text(header.rstrip("\n") + "\n\n" + "\n".join(ids) + "\n")


def main() -> None:
    tasks = load_tasks()
    out_dir = Path("subsets")
    out_dir.mkdir(exist_ok=True)

    smoke_ids = make_smoke(tasks)
    _write_subset(
        out_dir / "gaia-smoke.txt", smoke_ids,
        f"# engineered coverage: {SMOKE_PER_LEVEL} per level, alternating attachment/no-attachment",
    )
    print(f"wrote {len(smoke_ids)} ids to subsets/gaia-smoke.txt")

    dev30_ids = make_dev30(tasks)
    _write_subset(
        out_dir / "gaia-dev30.txt", dev30_ids,
        f"# seed={DEV30_SEED}, n={DEV30_N}, uniform random sample from load_tasks() (165 tasks)",
    )
    print(f"wrote {len(dev30_ids)} ids to subsets/gaia-dev30.txt")


if __name__ == "__main__":
    main()
