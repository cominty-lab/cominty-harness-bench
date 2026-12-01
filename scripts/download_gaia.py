"""Snapshot the GAIA 2023 validation split and the GAIA-Verified audit from Hugging
Face into data/gaia and data/gaia-verified."""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench.gaia import _read_rows  # noqa: E402  (reuse the same loader we validate against)

load_dotenv()

GAIA_REPO_ID = os.environ.get("GAIA_REPO_ID", "gaia-benchmark/GAIA")
GAIA_VERIFIED_REPO_ID = os.environ.get("GAIA_VERIFIED_REPO_ID", "anivenu/gaia-verified")

# Only the validation split 
GAIA_ALLOW_PATTERNS = ["2023/validation/*"]


def _download(repo_id: str, dest: Path, allow_patterns: list[str] | None = None) -> str:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN not set; GAIA and GAIA-Verified are gated datasets")
    local_path = Path(
        snapshot_download(repo_id=repo_id, repo_type="dataset", token=token, allow_patterns=allow_patterns)
    )

    dest.mkdir(parents=True, exist_ok=True)
    for item in local_path.iterdir():
        target = dest / item.name
        if target.exists():
            shutil.rmtree(target) if target.is_dir() else target.unlink()
        shutil.copytree(item, target) if item.is_dir() else shutil.copy2(item, target)

    return local_path.name  # the hub cache dir name encodes the resolved commit hash


def _inspect(dest: Path, label: str) -> None:
    """Print what actually got downloaded -- file paths and column names only,
    never row content."""
    print(f"  {label} files:")
    for p in sorted(dest.rglob("*")):
        if p.is_file():
            print(f"    {p.relative_to(dest)}")

    for folder in sorted({p.parent for p in dest.rglob("metadata.*")}):
        try:
            rows = _read_rows(folder)
        except FileNotFoundError:
            continue
        if rows:
            print(f"  {label} columns ({folder.relative_to(dest)}): {sorted(rows[0].keys())}")


def main() -> None:
    print(f"Downloading {GAIA_REPO_ID} -> data/gaia (validation split only)")
    gaia_rev = _download(GAIA_REPO_ID, Path("data/gaia"), allow_patterns=GAIA_ALLOW_PATTERNS)
    print(f"  revision: {gaia_rev}")
    _inspect(Path("data/gaia"), "gaia")

    print(f"Downloading {GAIA_VERIFIED_REPO_ID} -> data/gaia-verified")
    verified_rev = _download(GAIA_VERIFIED_REPO_ID, Path("data/gaia-verified"))
    print(f"  revision: {verified_rev}")
    _inspect(Path("data/gaia-verified"), "gaia-verified")

    Path("data").mkdir(exist_ok=True)
    (Path("data") / "revisions.json").write_text(json.dumps({
        "gaia_repo_id": GAIA_REPO_ID, "gaia_revision": gaia_rev,
        "verified_repo_id": GAIA_VERIFIED_REPO_ID, "verified_revision": verified_rev,
    }, indent=2))
    print("Wrote data/revisions.json")
    print("\nCheck the columns printed above against bench/gaia.py's expectations "
          "(task_id, Level, Question, Final answer, file_name / task_id, Final answer) "
          "before trusting a run against this data.")


if __name__ == "__main__":
    main()
