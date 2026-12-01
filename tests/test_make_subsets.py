"""scripts/make_subsets.py's selection logic, on invented tasks -- never real GAIA ids."""
from pathlib import Path

from bench.gaia import GaiaTask
from scripts.make_subsets import make_dev30, make_smoke


def _task(task_id, level, has_attachment):
    return GaiaTask(
        task_id=task_id, level=level, question="Q?", gold="42",
        file_path=Path(f"data/gaia/2023/validation/{task_id}.txt") if has_attachment else None,
        verified=True, gold_verified="42",
    )


def _population(n_per_level=10):
    tasks = {}
    for level in (1, 2, 3):
        for i in range(n_per_level):
            task_id = f"L{level}-{i:02d}"
            tasks[task_id] = _task(task_id, level, has_attachment=(i % 2 == 0))
    return tasks


# ---- make_smoke -------------------------------------------------------------
def test_make_smoke_respects_per_level_counts():
    tasks = _population()
    ids = make_smoke(tasks, per_level={1: 4, 2: 4, 3: 2})
    levels = [tasks[i].level for i in ids]
    assert levels.count(1) == 4
    assert levels.count(2) == 4
    assert levels.count(3) == 2
    assert len(ids) == 10


def test_make_smoke_alternates_attachment_and_no_attachment():
    tasks = _population()
    ids = make_smoke(tasks, per_level={1: 4})
    has_attachment = [tasks[i].file_path is not None for i in ids]
    # 4 picks alternating with/without starting with "with": True, False, True, False
    assert has_attachment == [True, False, True, False]


def test_make_smoke_is_deterministic():
    tasks = _population()
    assert make_smoke(tasks) == make_smoke(tasks)


def test_make_smoke_handles_level_with_only_one_kind():
    # a level with no attachments at all must not crash or short the count
    tasks = {f"L1-{i}": _task(f"L1-{i}", 1, has_attachment=False) for i in range(5)}
    ids = make_smoke(tasks, per_level={1: 3})
    assert len(ids) == 3


# ---- make_dev30 ---------------------------------------------------------------
def test_make_dev30_returns_requested_count_without_duplicates():
    tasks = _population()
    ids = make_dev30(tasks, seed=0, n=15)
    assert len(ids) == 15
    assert len(set(ids)) == 15
    assert all(i in tasks for i in ids)


def test_make_dev30_is_deterministic_for_a_given_seed():
    tasks = _population()
    assert make_dev30(tasks, seed=42, n=10) == make_dev30(tasks, seed=42, n=10)


def test_make_dev30_different_seeds_usually_differ():
    tasks = _population()
    a = make_dev30(tasks, seed=1, n=15)
    b = make_dev30(tasks, seed=2, n=15)
    assert a != b
