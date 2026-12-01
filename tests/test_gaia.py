"""Prompt building, answer extraction and loading -- all on invented data, never real GAIA content."""
import json
from pathlib import Path

import pytest

from bench.gaia import GaiaTask, build_prompt, extract_answer, load_subset, load_tasks


def _task(**overrides):
    defaults = dict(
        task_id="t1", level=1, question="What is 2+2?", gold="4",
        file_path=None, verified=True, gold_verified="4",
    )
    defaults.update(overrides)
    return GaiaTask(**defaults)


# ---- build_prompt ---------------------------------------------------------
def test_prompt_without_attachment():
    p = build_prompt(_task())
    assert "attached file" not in p
    assert "FINAL ANSWER:" in p
    assert "Question: What is 2+2?" in p


def test_prompt_with_attachment():
    p = build_prompt(_task(file_path=Path("data/gaia/validation/report.xlsx")))
    assert "an attached file named report.xlsx" in p


# ---- extract_answer ---------------------------------------------------------
@pytest.mark.parametrize("reply, expected_answer, expected_by", [
    ("Some reasoning.\nFINAL ANSWER: 42", "42", "final_answer"),
    ("Some reasoning.\nfinal answer: 42", "42", "final_answer"),       # case-insensitive
    ("FINAL ANSWER: 42\nFINAL ANSWER: 43", "43", "final_answer"),      # last marker wins
    ("FINAL ANSWER: **42**", "42", "final_answer"),                    # markdown stripped
    ("FINAL ANSWER: `42`", "42", "final_answer"),
    ("FINAL ANSWER: 42.", "42", "final_answer"),                       # trailing period stripped
    ("FINAL ANSWER: \"Paris\"", "Paris", "final_answer"),               # surrounding quotes stripped
    ("FINAL ANSWER:   42  ", "42", "final_answer"),                     # whitespace stripped
    ("**FINAL ANSWER:** 42", "42", "final_answer"),                    # marker itself wrapped in markdown
    ("**FINAL ANSWER**: 42", "42", "final_answer"),
    ("Reasoning.\nFINAL ANSWER: the U.S.", "the U.S.", "final_answer"),  # abbreviation dot kept
    ("No marker here.\nJust a last line.", "Just a last line", "fallback"),  # trailing period stripped too
    ("", None, "none"),
    (None, None, "none"),
    ("   \n  \n", None, "none"),
])
def test_extract_answer(reply, expected_answer, expected_by):
    answer, by = extract_answer(reply)
    assert answer == expected_answer
    assert by == expected_by


# ---- load_tasks / load_subset (synthetic temp dataset) --------------------
@pytest.fixture
def gaia_root(tmp_path):
    root = tmp_path / "gaia"
    verified_root = tmp_path / "gaia-verified"
    val_dir = root / "2023" / "validation"  # the repo's actual layout, not root/validation
    verified_val_dir = verified_root / "2023" / "validation"  # same layout for the verified repo
    val_dir.mkdir(parents=True)
    verified_val_dir.mkdir(parents=True)

    rows = [
        {"task_id": "a1", "Level": 1, "Question": "Q1?", "Final answer": "1", "file_name": None},
        {"task_id": "a2", "Level": 2, "Question": "Q2?", "Final answer": "2", "file_name": "doc.txt"},
        {"task_id": "a3", "Level": 3, "Question": "Q3?", "Final answer": "3", "file_name": None},
    ]
    with open(val_dir / "metadata.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    # a3 dropped by the audit; a2's answer corrected
    verified_rows = [
        {"task_id": "a1", "Final answer": "1"},
        {"task_id": "a2", "Final answer": "2-corrected"},
    ]
    with open(verified_val_dir / "metadata.jsonl", "w") as fh:
        for r in verified_rows:
            fh.write(json.dumps(r) + "\n")

    return root, verified_root


def test_load_tasks_joins_verified(gaia_root):
    root, verified_root = gaia_root
    tasks = load_tasks(root=root, verified_root=verified_root)
    assert set(tasks) == {"a1", "a2", "a3"}
    assert tasks["a1"].verified is True and tasks["a1"].gold_verified == "1"
    assert tasks["a2"].gold_verified == "2-corrected"
    assert tasks["a3"].verified is False and tasks["a3"].gold_verified is None
    assert tasks["a2"].file_path == root / "2023" / "validation" / "doc.txt"


def test_load_tasks_reads_parquet_when_jsonl_absent(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = tmp_path / "gaia"
    verified_root = tmp_path / "gaia-verified"
    val_dir = root / "2023" / "validation"
    verified_val_dir = verified_root / "2023" / "validation"
    val_dir.mkdir(parents=True)
    verified_val_dir.mkdir(parents=True)

    table = pa.table({
        "task_id": ["p1"], "Level": [1], "Question": ["Q?"], "Final answer": ["7"], "file_name": [None],
    })
    pq.write_table(table, val_dir / "metadata.parquet")
    (verified_val_dir / "metadata.jsonl").write_text(json.dumps({"task_id": "p1", "Final answer": "7"}) + "\n")

    tasks = load_tasks(root=root, verified_root=verified_root)
    assert tasks["p1"].gold == "7"


def test_load_tasks_requires_verified_dataset(gaia_root):
    root, _ = gaia_root
    with pytest.raises(FileNotFoundError):
        load_tasks(root=root, verified_root="/nonexistent")


def test_load_subset_full(gaia_root):
    root, verified_root = gaia_root
    tasks = load_tasks(root=root, verified_root=verified_root)
    assert {t.task_id for t in load_subset("full", tasks)} == {"a1", "a2", "a3"}


def test_load_subset_from_explicit_path(gaia_root, tmp_path):
    root, verified_root = gaia_root
    tasks = load_tasks(root=root, verified_root=verified_root)
    subset_file = tmp_path / "ids.txt"
    subset_file.write_text("a1\n# comment\n\na3\n")
    result = load_subset(str(subset_file), tasks)
    assert [t.task_id for t in result] == ["a1", "a3"]


def test_load_subset_unknown_id_raises(gaia_root, tmp_path):
    root, verified_root = gaia_root
    tasks = load_tasks(root=root, verified_root=verified_root)
    subset_file = tmp_path / "ids.txt"
    subset_file.write_text("does-not-exist\n")
    with pytest.raises(KeyError):
        load_subset(str(subset_file), tasks)
