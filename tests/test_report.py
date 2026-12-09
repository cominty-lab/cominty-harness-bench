import io
import json

from rich.console import Console

from bench.report import load_run, print_compare, print_report


def _make_run(tmp_path, name, rows, metadata_overrides=None):
    run_dir = tmp_path / name
    run_dir.mkdir()
    metadata = {
        "run_id": name, "base_url": "http://localhost", "model": "Fake Model (High)",
        "subset": "smoke", "attempts": 1, "label": "test", "status": "completed",
        "harness_version": "abc123",
    }
    metadata.update(metadata_overrides or {})
    (run_dir / "metadata.json").write_text(json.dumps(metadata))
    with open(run_dir / "tasks.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return run_dir


ROWS = [
    {"task_id": "t1", "level": 1, "status": "success", "correct": True,
     "correct_verified": True, "in_verified": True, "cost": {"total": "1.0"}, "t_total": 5.0,
     "extracted_by": "final_answer", "extracted_answer": "4"},
    {"task_id": "t2", "level": 2, "status": "success", "correct": False,
     "correct_verified": False, "in_verified": True, "cost": {"total": "2.0"}, "t_total": 20.0,
     "extracted_by": "final_answer", "extracted_answer": "wrong"},
    {"task_id": "t3", "level": 1, "status": "infra_error", "correct": False, "in_verified": False},
]


def test_load_run(tmp_path):
    run_dir = _make_run(tmp_path, "run1", ROWS)
    metadata, rows = load_run(run_dir)
    assert metadata["run_id"] == "run1"
    assert len(rows) == 3


def test_print_report_runs_and_shows_score(tmp_path):
    run_dir = _make_run(tmp_path, "run1", ROWS)
    buf = io.StringIO()
    console = Console(file=buf, width=120)
    print_report(run_dir, console=console)
    output = buf.getvalue()
    assert "run1" in output
    assert "Score" in output
    assert "Health" in output
    assert "t2" in output  # the one real failure shows up


def test_print_compare_runs_and_shows_delta(tmp_path):
    run_a = _make_run(tmp_path, "run_a", ROWS)
    rows_b = [dict(r, correct=True, correct_verified=True) for r in ROWS if r["task_id"] != "t3"]
    run_b = _make_run(tmp_path, "run_b", rows_b, {"label": "variant"})
    buf = io.StringIO()
    console = Console(file=buf, width=120)
    print_compare(run_a, run_b, console=console)
    output = buf.getvalue()
    assert "run_a" in output
    assert "run_b" in output
    assert "Score delta" in output
    assert "label" in output  # metadata diff table shows the differing field


def test_print_compare_tracks_canary_and_agent_id(tmp_path):
    run_a = _make_run(tmp_path, "run_a", ROWS, {"canary_input_tokens": 100, "agent_id": "agent-old"})
    run_b = _make_run(tmp_path, "run_b", ROWS, {"canary_input_tokens": 9000, "agent_id": "agent-new"})
    buf = io.StringIO()
    console = Console(file=buf, width=120)
    print_compare(run_a, run_b, console=console)
    output = buf.getvalue()
    assert "canary_input_tokens" in output
    assert "agent_id" in output


def test_print_compare_tracks_timeout_and_pricing_file(tmp_path):
    run_a = _make_run(tmp_path, "run_a", ROWS, {"timeout_s": 900, "pricing_file": "pricing/2026-11.toml"})
    run_b = _make_run(tmp_path, "run_b", ROWS, {"timeout_s": 300, "pricing_file": "pricing/2026-11-openai-direct.toml"})
    buf = io.StringIO()
    console = Console(file=buf, width=120)
    print_compare(run_a, run_b, console=console)
    output = buf.getvalue()
    assert "timeout_s" in output
    assert "pricing_file" in output


def test_print_report_warns_on_bench_error_and_shows_attachment_table(tmp_path):
    rows = ROWS + [
        {"task_id": "t4", "level": 1, "status": "bench_error", "correct": False,
         "in_verified": False, "attachment_type": ".wav", "has_attachment": True,
         "error": "upload: OSError: disk on fire"},
    ]
    run_dir = _make_run(tmp_path, "run1", rows)
    buf = io.StringIO()
    console = Console(file=buf, width=120)
    print_report(run_dir, console=console)
    output = buf.getvalue()
    assert "bench_error" in output
    assert "Coverage by attachment type" in output
    assert ".wav" in output


def test_print_report_shows_cost_fixed_ratio_when_present(tmp_path):
    rows = [dict(r, cost_fixed=float(r["cost"]["total"])) for r in ROWS if r["status"] == "success"]
    run_dir = _make_run(tmp_path, "run1", rows)
    buf = io.StringIO()
    console = Console(file=buf, width=120)
    print_report(run_dir, console=console)
    output = buf.getvalue()
    assert "cost_fixed / cost.total ratio" in output
