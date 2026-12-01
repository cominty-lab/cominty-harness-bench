import pytest

from bench.stats import bootstrap_ci, paired_delta, pass_at_k, pass_hat_k, summarize, task_means


# ---- task_means -------------------------------------------------------------
def test_task_means_averages_attempts():
    rows = [
        {"task_id": "t1", "status": "success", "correct": True},
        {"task_id": "t1", "status": "success", "correct": False},
        {"task_id": "t2", "status": "success", "correct": True},
    ]
    assert task_means(rows) == {"t1": 0.5, "t2": 1.0}


def test_task_means_excludes_infra_error():
    rows = [
        {"task_id": "t1", "status": "infra_error", "correct": True},
        {"task_id": "t1", "status": "success", "correct": False},
    ]
    assert task_means(rows) == {"t1": 0.0}


def test_task_means_all_infra_error_drops_task():
    rows = [{"task_id": "t1", "status": "infra_error", "correct": True}]
    assert task_means(rows) == {}


def test_task_means_excludes_bench_error_too():
    rows = [
        {"task_id": "t1", "status": "bench_error", "correct": True},
        {"task_id": "t1", "status": "success", "correct": False},
    ]
    assert task_means(rows) == {"t1": 0.0}


# ---- bootstrap_ci ------------------------------------------------------------
def test_bootstrap_ci_constant_values():
    mean, lo, hi = bootstrap_ci([1.0, 1.0, 1.0, 1.0])
    assert mean == 1.0
    assert lo == 1.0
    assert hi == 1.0


def test_bootstrap_ci_mean_matches_hand_computation():
    mean, lo, hi = bootstrap_ci([0.0, 1.0, 0.0, 1.0])
    assert mean == 0.5
    assert lo <= 0.5 <= hi


def test_bootstrap_ci_empty():
    mean, lo, hi = bootstrap_ci([])
    assert mean != mean  # nan


# ---- pass@k / pass^k ---------------------------------------------------------
@pytest.mark.parametrize("n, c, k, expected", [
    (5, 5, 1, 1.0),
    (5, 0, 1, 0.0),
    (4, 2, 2, 5 / 6),   # 1 - C(2,2)/C(4,2) = 1 - 1/6
    (10, 3, 1, 0.3),
])
def test_pass_at_k(n, c, k, expected):
    assert pass_at_k(n, c, k) == pytest.approx(expected)


@pytest.mark.parametrize("n, c, k, expected", [
    (5, 5, 1, 1.0),
    (5, 0, 1, 0.0),
    (4, 2, 2, 1 / 6),   # C(2,2)/C(4,2)
    (10, 3, 1, 0.3),
])
def test_pass_hat_k(n, c, k, expected):
    assert pass_hat_k(n, c, k) == pytest.approx(expected)


def test_pass_at_k_rejects_k_above_n():
    with pytest.raises(ValueError):
        pass_at_k(3, 2, 5)


# ---- paired_delta --------------------------------------------------------------
def test_paired_delta_on_common_tasks_only():
    rows_a = [
        {"task_id": "t1", "status": "success", "correct": False},
        {"task_id": "t2", "status": "success", "correct": True},
        {"task_id": "only_a", "status": "success", "correct": True},
    ]
    rows_b = [
        {"task_id": "t1", "status": "success", "correct": True},
        {"task_id": "t2", "status": "success", "correct": True},
        {"task_id": "only_b", "status": "success", "correct": False},
    ]
    delta, lo, hi, n_common = paired_delta(rows_a, rows_b)
    assert n_common == 2
    assert delta == pytest.approx(0.5)  # t1: 0->1 (+1), t2: 1->1 (0); mean +0.5


def test_paired_delta_no_common_tasks():
    delta, lo, hi, n_common = paired_delta(
        [{"task_id": "a", "status": "success", "correct": True}],
        [{"task_id": "b", "status": "success", "correct": True}],
    )
    assert n_common == 0
    assert delta != delta  # nan


# ---- summarize ------------------------------------------------------------------
def test_summarize_hand_computation():
    rows = [
        {"task_id": "t1", "level": 1, "status": "success", "correct": True, "correct_verified": True,
         "in_verified": True, "cost": {"total": "1.0"}, "t_total": 10.0, "t_result": 8.0},
        {"task_id": "t2", "level": 2, "status": "success", "correct": False, "correct_verified": False,
         "in_verified": True, "cost": {"total": "3.0"}, "t_total": 30.0, "t_result": 25.0},
        {"task_id": "t3", "level": 1, "status": "timeout", "correct": False, "in_verified": False,
         "cost": {"total": "0.5"}, "t_total": 900.0},
        {"task_id": "t4", "level": 2, "status": "infra_error", "correct": False, "in_verified": False},
        {"task_id": "t5", "level": 1, "status": "bench_error", "correct": False, "in_verified": False},
    ]
    s = summarize(rows)
    assert s["n_attempts"] == 5
    assert s["status_counts"] == {"success": 2, "timeout": 1, "infra_error": 1, "bench_error": 1}
    # score: infra_error/bench_error excluded -> 3 scored tasks, 1 correct -> mean 1/3
    assert s["score"]["mean"] == pytest.approx(1 / 3)
    assert s["score"]["n_tasks"] == 3
    # verified score: only t1 (True) and t2 (False) marked in_verified -> mean 0.5
    assert s["score_verified"]["mean"] == pytest.approx(0.5)
    assert s["score_verified"]["n_tasks"] == 2
    # cost/time: infra_error (t4) and bench_error (t5) rows excluded, 3 remaining
    assert s["cost"]["total"] == pytest.approx(4.5)
    assert s["cost"]["n"] == 3
    assert s["time"]["median"] == pytest.approx(30.0)
    assert s["time_to_result"]["n"] == 2  # only t1/t2 have t_result
    assert s["time_to_result"]["median"] == pytest.approx(16.5)
    # per_level grouped straight from each row's own "level" field, no tasks dict needed
    assert s["per_level"][1]["n_tasks"] == 2  # t1 (success), t3 (timeout)
    assert s["per_level"][2]["n_tasks"] == 1  # t2 only (t4 excluded as infra_error)


def test_summarize_pass_at_k_with_multiple_attempts():
    rows = [
        {"task_id": "t1", "attempt": 1, "status": "success", "correct": True, "in_verified": False},
        {"task_id": "t1", "attempt": 2, "status": "success", "correct": False, "in_verified": False},
        {"task_id": "t1", "attempt": 3, "status": "success", "correct": False, "in_verified": False},
        {"task_id": "t2", "attempt": 1, "status": "success", "correct": True, "in_verified": False},
        {"task_id": "t2", "attempt": 2, "status": "success", "correct": True, "in_verified": False},
        {"task_id": "t2", "attempt": 3, "status": "success", "correct": True, "in_verified": False},
    ]
    s = summarize(rows, attempts=3)
    assert s["k"] == 3
    # t1: n=3,c=1 -> pass@3=1.0 (at least one success among all 3 attempts), pass^3=0.0
    # t2: n=3,c=3 -> pass@3=1.0, pass^3=1.0
    assert s["pass_at_k"] == pytest.approx(1.0)
    assert s["pass_hat_k"] == pytest.approx(0.5)


def test_summarize_defaults_to_k_1_when_attempts_not_given():
    rows = [{"task_id": "t1", "status": "success", "correct": True, "in_verified": False}]
    s = summarize(rows)
    assert s["k"] == 1
    assert s["pass_at_k"] == pytest.approx(1.0)
