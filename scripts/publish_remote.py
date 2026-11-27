"""Publish local Git history to remote after stripping all `.md` and `docs/` files.

Keeps `.md` files and `docs/` fully tracked on local branches while ensuring the
remote repository (`origin`) never contains any Markdown or `docs/` files in its
working tree or commit history.

Usage:
    git publish
    python scripts/publish_remote.py [--remote origin] [--branch main] [--target-branch main] [--dry-run]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from check_pre_push import find_excluded_in_commit


def _run(cmd: list[str], cwd: Path, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=check,
    )


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return _run(["git", "-c", "core.quotepath=false", *args], cwd=repo, check=check)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Push current branch to remote with all *.md and docs/ stripped from history."
    )
    parser.add_argument("--remote", default="origin", help="Remote name (default: origin)")
    parser.add_argument("--branch", default=None, help="Local source branch (default: current HEAD branch)")
    parser.add_argument(
        "--target-branch",
        default=None,
        help="Remote destination branch (default: same as --branch)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Filter and verify without pushing")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    branch = args.branch or _git(repo_root, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    if branch == "HEAD":
        raise SystemExit("Detached HEAD is not supported; pass --branch explicitly.")
    target_branch = args.target_branch or branch

    remote_url = _git(repo_root, "remote", "get-url", args.remote).stdout.strip()

    status = _git(repo_root, "status", "--short", "--untracked-files=no").stdout.strip()
    if status:
        print(
            "[WARN] Working tree has uncommitted tracked changes (only committed HEAD is published):\n"
            f"{status}\n",
            file=sys.stderr,
        )

    with tempfile.TemporaryDirectory(prefix="radar_publish_") as tmp_dir:
        tmp_repo = Path(tmp_dir) / "repo"
        print(f"[publish] Cloning local branch '{branch}' into isolated staging repo...")
        _run(
            [
                "git",
                "clone",
                "--no-hardlinks",
                "--single-branch",
                "--branch",
                branch,
                str(repo_root),
                str(tmp_repo),
            ],
            cwd=repo_root,
        )

        print("[publish] Stripping all '*.md' and 'docs/' paths from staged history...")
        _git(
            tmp_repo,
            "filter-repo",
            "--invert-paths",
            "--path-regex",
            r"(?i)\.md$",
            "--path",
            "docs",
            "--force",
        )

        head_sha = _git(tmp_repo, "rev-parse", "HEAD").stdout.strip()
        tree_hits, hist_hits = find_excluded_in_commit(tmp_repo, head_sha)
        if tree_hits or hist_hits:
            raise RuntimeError(
                f"Sanitization failed! Remaining excluded paths: tree={tree_hits}, history={hist_hits}"
            )

        commit_count = _git(tmp_repo, "rev-list", "--count", "HEAD").stdout.strip()
        print(
            f"[publish] Verified clean filtered history: {commit_count} commits, "
            "0 `.md` files, 0 `docs/` files."
        )

        if args.dry_run:
            print(f"[publish] --dry-run enabled; skipping push to {args.remote}/{target_branch}.")
            return 0

        print(f"[publish] Pushing filtered history to {remote_url} ({target_branch})...")
        push_proc = _git(
            tmp_repo,
            "push",
            "--force",
            remote_url,
            f"HEAD:refs/heads/{target_branch}",
            check=False,
        )
        if push_proc.stdout.strip():
            print(push_proc.stdout.strip())
        if push_proc.stderr.strip():
            print(push_proc.stderr.strip(), file=sys.stderr)
        if push_proc.returncode != 0:
            return push_proc.returncode

    _git(repo_root, "fetch", args.remote, target_branch)
    print(
        f"[publish] Done! Remote '{args.remote}/{target_branch}' updated without `.md` or `docs/` "
        f"(local '{branch}' remains fully tracked)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
