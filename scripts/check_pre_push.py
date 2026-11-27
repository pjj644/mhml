"""Pre-push guard preventing accidental remote pushes with Markdown or docs/ files.

Invoked automatically by `.git/hooks/pre-push`. Blocks any direct `git push`
whose tree or commits contain `*.md` files or paths under `docs/`, and directs
the user to run `git publish` instead.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ZERO_SHA = "0" * 40


def is_excluded_path(rel_path: str) -> bool:
    """Return True if a repository-relative path must never be pushed to remote."""
    norm = rel_path.strip().replace("\\", "/")
    if not norm:
        return False
    return norm == "docs" or norm.startswith("docs/") or norm.lower().endswith(".md")


def _run_git(repo_root: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-c", "core.quotepath=false", *args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return proc.stdout


def find_excluded_in_commit(repo_root: Path, commit_sha: str) -> tuple[list[str], list[str]]:
    """Return (tree_hits, history_hits) of excluded paths reachable from commit_sha."""
    tree_out = _run_git(repo_root, "ls-tree", "-r", "--name-only", commit_sha)
    tree_hits = sorted({p for p in tree_out.splitlines() if is_excluded_path(p)})

    hist_out = _run_git(repo_root, "log", "--name-only", "--pretty=format:", commit_sha)
    hist_hits = sorted({p for p in hist_out.splitlines() if is_excluded_path(p)})
    return tree_hits, hist_hits


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    stdin_lines = [line.strip() for line in sys.stdin.read().splitlines() if line.strip()]
    if not stdin_lines:
        return 0

    all_tree_hits: set[str] = set()
    all_hist_hits: set[str] = set()
    for line in stdin_lines:
        parts = line.split()
        if len(parts) < 4:
            continue
        _local_ref, local_sha, _remote_ref, _remote_sha = parts[:4]
        if local_sha == ZERO_SHA:
            continue
        tree_hits, hist_hits = find_excluded_in_commit(repo_root, local_sha)
        all_tree_hits.update(tree_hits)
        all_hist_hits.update(hist_hits)

    if all_tree_hits or all_hist_hits:
        sample = sorted(all_tree_hits | all_hist_hits)[:8]
        sys.stderr.write(
            "\n[BLOCKED by pre-push hook] Direct `git push` would expose local `.md` or `docs/` files to the remote.\n"
            f"  Detected excluded paths (sample of {len(all_tree_hits | all_hist_hits)}): {sample}\n"
            "  Please use `git publish` (or `python scripts/publish_remote.py`) to push a filtered history without `.md` or `docs/`.\n\n"
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
