"""GAIA 2023 validation: task loading, GAIA-Verified join, prompt, answer extraction"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GaiaTask:
    task_id: str
    level: int
    question: str
    gold: str
    file_path: Path | None
    verified: bool            # False if the GAIA-Verified audit dropped this task
    gold_verified: str | None  # None if removed by the audit, else the (possibly corrected) answer


def _read_rows(folder: Path) -> list[dict]:
    """metadata.jsonl if present, else metadata.parquet """
    jsonl_path = folder / "metadata.jsonl"
    if jsonl_path.exists():
        return [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    parquet_path = folder / "metadata.parquet"
    if parquet_path.exists():
        import pyarrow.parquet as pq
        return pq.read_table(parquet_path).to_pylist()
    raise FileNotFoundError(f"no metadata.jsonl/.parquet in {folder}; run `inv download-gaia` first")


def _load_verified(verified_root: Path) -> dict[str, dict] | None:
    try:
        rows = _read_rows(Path(verified_root) / "2023" / "validation")  # same layout as the main GAIA repo
    except FileNotFoundError:
        return None
    return {row["task_id"]: row for row in rows}


def load_tasks(root: str | Path = "data/gaia", verified_root: str | Path = "data/gaia-verified") -> dict[str, GaiaTask]:
    """Load the 165-task validation split, joined against the GAIA-Verified audit.

    Raises FileNotFoundError if either dataset hasn't been downloaded yet
    """
    val_dir = Path(root) / "2023" / "validation"
    rows = _read_rows(val_dir)

    verified_map = _load_verified(Path(verified_root))
    if verified_map is None:
        raise FileNotFoundError(
            f"GAIA-Verified metadata not found under {verified_root}; run `inv download-gaia` first"
        )

    tasks: dict[str, GaiaTask] = {}
    for row in rows:
        task_id = row["task_id"]
        file_name = row.get("file_name") or None
        file_path = (val_dir / file_name) if file_name else None
        vrow = verified_map.get(task_id)
        tasks[task_id] = GaiaTask(
            task_id=task_id,
            level=int(row["Level"]),
            question=row["Question"],
            gold=row["Final answer"],
            file_path=file_path,
            verified=vrow is not None,
            gold_verified=vrow["Final answer"] if vrow else None,
        )
    return tasks


def load_subset(name_or_path: str, tasks: dict[str, GaiaTask]) -> list[GaiaTask]:
    """'full' = every task, else a committed subsets/gaia-<name>.txt or an arbitrary path,
    one task id per line."""
    if name_or_path == "full":
        ids = list(tasks.keys())
    else:
        candidate = Path(name_or_path)
        path = candidate if candidate.exists() else Path("subsets") / f"gaia-{name_or_path}.txt"
        if not path.exists():
            raise FileNotFoundError(f"subset not found: {name_or_path!r} (looked at {path})")
        ids = [
            line.strip()
            for line in path.read_text().splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]

    missing = [i for i in ids if i not in tasks]
    if missing:
        raise KeyError(f"subset {name_or_path!r} references unknown task ids: {missing[:5]}")
    return [tasks[i] for i in ids]


def build_prompt(task: GaiaTask) -> str:
    attachment = f", and an attached file named {task.file_path.name}" if task.file_path else ""
    return (
        f"You are given a question{attachment}.\n"
        "Solve it. Finish your reply with one line in this exact format:\n"
        "FINAL ANSWER: <answer>\n"
        "<answer> must be a number, as few words as possible, or a comma-separated list.\n"
        "Numbers: no thousands separators, no units ($, %) unless asked.\n"
        "Strings: no articles, no abbreviations, digits in plain text unless asked.\n"
        "No Markdown in the FINAL ANSWER line.\n"
        "\n"
        f"Question: {task.question}"
    )



_FINAL_RE = re.compile(r"final\s*answer\s*[*_`]*\s*:\s*[*_`]*\s*(.*)$", re.IGNORECASE)
_ABBREV_RE = re.compile(r"(?:[A-Za-z]\.){2,}$")


def _clean(s: str) -> str:
    s = s.strip()
    s = s.strip("*`_")
    s = s.strip()
    if not _ABBREV_RE.search(s):
        s = s.rstrip(".")
    s = s.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'":
        s = s[1:-1]
    return s.strip()


def extract_answer(reply: str | None) -> tuple[str | None, str]:
    """(answer, "final_answer" | "fallback" | "none"). Last FINAL ANSWER: line wins;
    no marker found -> last non-empty line, flagged "fallback"; empty reply -> (None, "none")."""
    if not reply or not reply.strip():
        return None, "none"
    lines = reply.splitlines()
    for line in reversed(lines):
        m = _FINAL_RE.search(line)
        if m:
            return _clean(m.group(1)), "final_answer"
    for line in reversed(lines):
        if line.strip():
            return _clean(line), "fallback"
    return None, "none"
