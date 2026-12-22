"""Cross-platform isolated git worktree manager with hydration, diffs, and safe merges."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .config import default_worktree_dir, hidden_subprocess_kwargs

BRANCH_PREFIX = "hermes-flock/"


@dataclass
class WorktreeInfo:
    """Metadata describing an isolated git worktree created for a worker."""

    repo_root: str
    worktree_path: str
    branch: str
    base_ref: str
    base_sha: str
    hydrated_symlinks: list[str] = field(default_factory=list)
    copied_files: list[str] = field(default_factory=list)
    hydration_notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class WorktreeDiff:
    """Structured inspection of a worktree's tracked changes and untracked files."""

    exists: bool
    worktree_path: str
    branch: str = ""
    base_sha: str | None = None
    status_short: str = ""
    diff_stat: str = ""
    staged_diff_stat: str = ""
    files_changed: int = 0
    insertions: int = 0
    deletions: int = 0
    unified_diff: str = ""
    untracked_files: list[str] = field(default_factory=list)
    untracked_previews: dict[str, str] = field(default_factory=dict)
    combined_diff: str = ""
    recent_commits: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MergeResult:
    """Outcome of merging or cherry-picking a winning worktree branch into the target repo."""

    merged: bool
    strategy: str
    repo_root: str
    branch: str
    merged_sha: str | None = None
    committed_dirty_sha: str | None = None
    conflicts: list[str] = field(default_factory=list)
    error: str | None = None
    worktree_cleanup: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def default_worktree_base(state_path: Path | None = None) -> Path:
    """Return the default base directory for isolated git worktrees."""
    return default_worktree_dir(state_path)


def _slug(value: str, fallback: str = "worker") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", (value or "").strip()).strip("-._")
    return (cleaned[:40] or fallback).lower()


def _run_git(
    args: list[str],
    cwd: str | Path,
    timeout: int = 30,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        **hidden_subprocess_kwargs(),
    )


def _is_safe_rel_path(root: Path, rel: str) -> Path | None:
    clean = (rel or "").strip()
    if not clean:
        return None
    p = Path(clean)
    if p.is_absolute():
        return None
    try:
        resolved_root = root.resolve()
        candidate = (resolved_root / p).resolve()
        candidate.relative_to(resolved_root)
        return candidate
    except (OSError, ValueError):
        return None


def _is_link_or_junction(path: Path) -> bool:
    if path.is_symlink():
        return True
    if sys.platform == "win32":
        try:
            st = os.lstat(path)
            # FILE_ATTRIBUTE_REPARSE_POINT = 0x0400
            return bool(getattr(st, "st_file_attributes", 0) & 0x0400)
        except OSError:
            return False
    return False


def _create_symlink_or_junction(src: Path, dst: Path) -> str | None:
    """Create symlink (falling back to Windows directory junction if unprivileged)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    is_dir = src.is_dir()
    try:
        os.symlink(str(src), str(dst), target_is_directory=is_dir)
        return None
    except OSError as exc:
        if sys.platform == "win32" and is_dir:
            res = subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(dst), str(src)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
                **hidden_subprocess_kwargs(),
            )
            if res.returncode == 0:
                return None
            return f"junction failed ({res.stderr.strip() or res.stdout.strip()})"
        return str(exc)


def _unlink_link_or_junction(path: Path) -> None:
    """Remove a symlink or Windows directory junction WITHOUT traversing into its target."""
    if not _is_link_or_junction(path):
        return
    try:
        if sys.platform == "win32" and path.is_dir():
            os.rmdir(path)
        else:
            path.unlink()
    except OSError:
        pass


def create_worktree(
    repo_dir: str | Path,
    worker_name: str,
    *,
    base_ref: str = "HEAD",
    worktree_base: Path | None = None,
    symlink_deps: list[str] | None = None,
    copy_files: list[str] | None = None,
) -> WorktreeInfo:
    """Create an isolated git worktree + branch with optional dependency hydration."""
    target = Path(repo_dir).expanduser().resolve()
    if not target.is_dir():
        raise ValueError(f"Repository directory does not exist: {target}")

    probe = _run_git(["rev-parse", "--show-toplevel"], cwd=target)
    if probe.returncode != 0:
        raise ValueError(
            f"Cannot create git worktree: {target} is not inside a git repository ({probe.stderr.strip()})."
        )
    repo_root = Path(probe.stdout.strip()).resolve()
    rev = _run_git(["rev-parse", "--verify", f"{base_ref}^{{commit}}"], cwd=repo_root)
    if rev.returncode != 0 or not rev.stdout.strip():
        raise RuntimeError(
            f"git rev-parse failed for base_ref {base_ref!r} in {repo_root}: "
            f"{rev.stderr.strip() or rev.stdout.strip()}"
        )
    base_sha = rev.stdout.strip()

    short_id = uuid.uuid4().hex[:8]
    w_slug = _slug(worker_name)
    r_slug = _slug(repo_root.name, fallback="repo")
    base_dir = (worktree_base or default_worktree_base()).expanduser().resolve()
    wt_path = base_dir / r_slug / f"{w_slug}-{short_id}"
    wt_path.parent.mkdir(parents=True, exist_ok=True)
    branch = f"{BRANCH_PREFIX}{w_slug}-{short_id}"

    res = _run_git(
        ["worktree", "add", "-b", branch, str(wt_path), base_sha],
        cwd=repo_root,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"git worktree add failed for {repo_root}: {res.stderr.strip() or res.stdout.strip()}"
        )

    hydrated_symlinks: list[str] = []
    copied_files: list[str] = []
    hydration_notes: list[str] = []

    for rel in symlink_deps or []:
        src = _is_safe_rel_path(repo_root, rel)
        if src is None:
            hydration_notes.append(f"Skipped unsafe symlink_deps path: {rel!r}")
            continue
        if not src.exists():
            continue
        dst = wt_path / rel
        if dst.exists() or _is_link_or_junction(dst):
            continue
        err = _create_symlink_or_junction(src, dst)
        if err is None:
            hydrated_symlinks.append(rel)
        else:
            hydration_notes.append(f"Could not symlink {rel!r}: {err}")

    for rel in copy_files or []:
        src = _is_safe_rel_path(repo_root, rel)
        if src is None:
            hydration_notes.append(f"Skipped unsafe copy_files path: {rel!r}")
            continue
        if not src.exists():
            continue
        dst = wt_path / rel
        if dst.exists():
            continue
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.is_dir():
                shutil.copytree(src, dst, symlinks=True)
            else:
                shutil.copy2(src, dst)
            copied_files.append(rel)
        except OSError as exc:
            hydration_notes.append(f"Could not copy {rel!r}: {exc}")

    return WorktreeInfo(
        repo_root=str(repo_root),
        worktree_path=str(wt_path),
        branch=branch,
        base_ref=base_ref,
        base_sha=base_sha,
        hydrated_symlinks=hydrated_symlinks,
        copied_files=copied_files,
        hydration_notes=hydration_notes,
    )


def _parse_numstat(output: str) -> tuple[int, int, int]:
    files = 0
    ins = 0
    dels = 0
    for line in (output or "").splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        files += 1
        if parts[0].isdigit():
            ins += int(parts[0])
        if parts[1].isdigit():
            dels += int(parts[1])
    return files, ins, dels


def inspect_worktree(
    worktree_path: str | Path,
    *,
    base_sha: str | None = None,
    max_diff_chars: int = 16000,
    ignore_untracked: list[str] | None = None,
) -> WorktreeDiff:
    """Capture status, unified diff vs ``base_sha``, line stats, and untracked file previews."""
    wt = Path(worktree_path).expanduser()
    if not wt.exists():
        return WorktreeDiff(exists=False, worktree_path=str(wt), base_sha=base_sha)

    branch_res = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], cwd=wt)
    status_res = _run_git(["status", "--short"], cwd=wt)
    diff_stat_res = _run_git(
        ["diff", "--stat", base_sha] if base_sha else ["diff", "--stat"],
        cwd=wt,
    )
    staged_stat_res = _run_git(["diff", "--cached", "--stat"], cwd=wt)
    numstat_res = _run_git(
        ["diff", "--numstat", base_sha] if base_sha else ["diff", "--numstat"],
        cwd=wt,
    )
    files_changed, insertions, deletions = _parse_numstat(numstat_res.stdout)

    # Unified diff against base_sha (falls back to unstaged + staged if no base_sha)
    unified_parts: list[str] = []
    if base_sha:
        ud_res = _run_git(["diff", base_sha], cwd=wt)
        if ud_res.returncode == 0 and (ud_res.stdout or "").strip():
            unified_parts.append(ud_res.stdout.strip())
    if not unified_parts:
        for args in (["diff"], ["diff", "--cached"]):
            r = _run_git(args, cwd=wt)
            if r.returncode == 0 and (r.stdout or "").strip():
                unified_parts.append(r.stdout.strip())
        if not base_sha:
            c_files, c_ins, c_del = _parse_numstat(_run_git(["diff", "--cached", "--numstat"], cwd=wt).stdout)
            files_changed += c_files
            insertions += c_ins
            deletions += c_del

    unified_diff = "\n\n".join(unified_parts)

    # Untracked files & bounded non-binary previews (skip hydrated symlinks/junctions)
    ignored_set = {Path(x).as_posix().rstrip("/") for x in (ignore_untracked or [])}
    untracked_res = _run_git(["ls-files", "--others", "--exclude-standard"], cwd=wt)
    raw_untracked = [ln.strip() for ln in (untracked_res.stdout or "").splitlines() if ln.strip()]
    untracked_files: list[str] = []
    untracked_previews: dict[str, str] = {}

    for rel in raw_untracked:
        norm_rel = Path(rel).as_posix().rstrip("/")
        top_seg = norm_rel.split("/", 1)[0]
        if norm_rel in ignored_set or top_seg in ignored_set:
            continue
        fpath = wt / rel
        if _is_link_or_junction(fpath) or _is_link_or_junction(wt / top_seg):
            continue
        untracked_files.append(rel)
        if len(untracked_previews) < 20 and fpath.is_file():
            try:
                raw = fpath.read_bytes()
                files_changed += 1
                if b"\x00" in raw[:4096]:
                    untracked_previews[rel] = f"[binary file, {len(raw)} bytes]"
                else:
                    decoded = raw.decode("utf-8", errors="replace")
                    insertions += len(decoded.splitlines())
                    preview = decoded[:2000]
                    if len(decoded) > 2000:
                        preview += "\n... [file preview truncated]"
                    untracked_previews[rel] = preview
            except OSError:
                continue

    log_res = _run_git(["log", "-n", "5", "--oneline"], cwd=wt)

    # Compose combined diff summary for judges and Web UI
    combined_parts: list[str] = []
    if (status_res.stdout or "").strip():
        combined_parts.append(f"=== STATUS ===\n{status_res.stdout.strip()}")
    if unified_diff:
        label = f"DIFF vs BASE ({base_sha[:10]})" if base_sha else "UNIFIED DIFF"
        combined_parts.append(f"=== {label} ===\n{unified_diff}")
    if untracked_previews:
        ut_blocks = [f"--- {rel} ---\n{txt}" for rel, txt in untracked_previews.items()]
        if len(untracked_files) > len(untracked_previews):
            ut_blocks.append(
                f"... ({len(untracked_files) - len(untracked_previews)} additional untracked files omitted)"
            )
        combined_parts.append("=== UNTRACKED FILES ===\n" + "\n\n".join(ut_blocks))

    combined_diff = "\n\n".join(combined_parts)
    if max_diff_chars > 0 and len(combined_diff) > max_diff_chars:
        combined_diff = (
            combined_diff[:max_diff_chars]
            + f"\n... [diff truncated {len(combined_diff) - max_diff_chars} chars]"
        )

    return WorktreeDiff(
        exists=True,
        worktree_path=str(wt),
        branch=branch_res.stdout.strip() if branch_res.returncode == 0 else "",
        base_sha=base_sha,
        status_short=(status_res.stdout or "").strip(),
        diff_stat=(diff_stat_res.stdout or "").strip(),
        staged_diff_stat=(staged_stat_res.stdout or "").strip(),
        files_changed=files_changed,
        insertions=insertions,
        deletions=deletions,
        unified_diff=unified_diff[:max_diff_chars] if max_diff_chars > 0 else unified_diff,
        untracked_files=untracked_files,
        untracked_previews=untracked_previews,
        combined_diff=combined_diff,
        recent_commits=[line for line in (log_res.stdout or "").splitlines() if line.strip()],
    )


def _git_identity_args(cwd: Path) -> list[str]:
    """Return fallback ``-c user.name/email`` args only when git identity is unconfigured."""
    name_res = _run_git(["config", "user.name"], cwd=cwd)
    email_res = _run_git(["config", "user.email"], cwd=cwd)
    extra: list[str] = []
    if name_res.returncode != 0 or not name_res.stdout.strip():
        extra.extend(["-c", "user.name=hermes-flock"])
    if email_res.returncode != 0 or not email_res.stdout.strip():
        extra.extend(["-c", "user.email=hermes-flock@users.noreply.github.com"])
    return extra


def commit_worktree_changes(
    worktree_path: str | Path,
    message: str = "chore(hermes-flock): snapshot winning worktree changes",
    *,
    exclude_paths: list[str] | None = None,
) -> str | None:
    """Stage and commit dirty worktree edits (excluding hydrated symlinks/files), returning SHA."""
    wt = Path(worktree_path).expanduser().resolve()
    if not wt.is_dir():
        return None

    status = _run_git(["status", "--porcelain"], cwd=wt)
    if not (status.stdout or "").strip():
        return None

    # Stage everything, then unstage excluded hydrated paths (e.g. .venv, node_modules, .env)
    excluded = set(exclude_paths or [])
    for entry in wt.iterdir():
        if _is_link_or_junction(entry):
            excluded.add(entry.name)

    add_res = _run_git(["add", "-A"], cwd=wt)
    if add_res.returncode != 0:
        raise RuntimeError(f"git add failed in {wt}: {add_res.stderr.strip() or add_res.stdout.strip()}")

    for ex in excluded:
        _run_git(["reset", "HEAD", "--", ex], cwd=wt)

    cached = _run_git(["diff", "--cached", "--name-only"], cwd=wt)
    if not (cached.stdout or "").strip():
        return None

    commit_cmd = [*_git_identity_args(wt), "commit", "-m", message]
    cres = _run_git(commit_cmd, cwd=wt)
    if cres.returncode != 0:
        raise RuntimeError(f"git commit failed in {wt}: {cres.stderr.strip() or cres.stdout.strip()}")
    sha_res = _run_git(["rev-parse", "HEAD"], cwd=wt)
    return sha_res.stdout.strip() if sha_res.returncode == 0 else None


def merge_worktree_branch(
    repo_root: str | Path,
    branch: str,
    *,
    strategy: str = "merge",
    base_sha: str | None = None,
    worktree_path: str | Path | None = None,
    commit_message: str | None = None,
    auto_commit_dirty: bool = True,
    cleanup_after: bool = False,
    exclude_paths: list[str] | None = None,
) -> MergeResult:
    """Merge or cherry-pick a worktree branch into *repo_root* cleanly with conflict detection."""
    root = Path(repo_root).expanduser().resolve()
    strat = (strategy or "merge").strip().lower()
    if strat not in ("merge", "cherry-pick"):
        raise ValueError(f"Unsupported merge strategy {strategy!r}; expected 'merge' or 'cherry-pick'.")

    if not root.is_dir():
        return MergeResult(
            merged=False,
            strategy=strat,
            repo_root=str(root),
            branch=branch,
            error=f"Target repository directory not found: {root}",
        )

    # Ensure target repo working tree is clean before modifying it
    dirty_root = _run_git(["status", "--porcelain"], cwd=root)
    if (dirty_root.stdout or "").strip():
        return MergeResult(
            merged=False,
            strategy=strat,
            repo_root=str(root),
            branch=branch,
            error="Target repository has uncommitted changes; commit or stash them before merging.",
        )

    committed_sha: str | None = None
    if auto_commit_dirty and worktree_path:
        committed_sha = commit_worktree_changes(
            worktree_path,
            message=commit_message or f"feat(hermes-flock): apply changes from {branch}",
            exclude_paths=exclude_paths,
        )

    id_args = _git_identity_args(root)
    if strat == "merge":
        res = _run_git([*id_args, "merge", "--no-edit", branch], cwd=root, timeout=60)
    else:
        commit_range = f"{base_sha}..{branch}" if base_sha else branch
        rev_list = _run_git(["rev-list", "--reverse", commit_range], cwd=root)
        commits = [ln.strip() for ln in (rev_list.stdout or "").splitlines() if ln.strip()]
        if not commits:
            return MergeResult(
                merged=True,
                strategy=strat,
                repo_root=str(root),
                branch=branch,
                merged_sha=_run_git(["rev-parse", "HEAD"], cwd=root).stdout.strip(),
                committed_dirty_sha=committed_sha,
            )
        res = _run_git([*id_args, "cherry-pick", *commits], cwd=root, timeout=60)

    if res.returncode != 0:
        conflict_res = _run_git(["diff", "--name-only", "--diff-filter=U"], cwd=root)
        conflicts = [ln.strip() for ln in (conflict_res.stdout or "").splitlines() if ln.strip()]
        # Always abort cleanly so the target repository is never left half-merged
        if strat == "merge":
            _run_git(["merge", "--abort"], cwd=root)
        else:
            _run_git(["cherry-pick", "--abort"], cwd=root)
        return MergeResult(
            merged=False,
            strategy=strat,
            repo_root=str(root),
            branch=branch,
            committed_dirty_sha=committed_sha,
            conflicts=conflicts,
            error=(res.stderr or res.stdout or f"git {strat} failed").strip(),
        )

    head_sha = _run_git(["rev-parse", "HEAD"], cwd=root).stdout.strip()
    cleanup_res: dict[str, Any] | None = None
    if cleanup_after and worktree_path:
        cleanup_res = remove_worktree(
            root,
            worktree_path,
            branch=branch,
            delete_branch=branch.startswith(BRANCH_PREFIX),
        )

    return MergeResult(
        merged=True,
        strategy=strat,
        repo_root=str(root),
        branch=branch,
        merged_sha=head_sha or None,
        committed_dirty_sha=committed_sha,
        worktree_cleanup=cleanup_res,
    )


def remove_worktree(
    repo_root: str | Path,
    worktree_path: str | Path,
    *,
    branch: str | None = None,
    delete_branch: bool = False,
    hydrated_symlinks: list[str] | None = None,
) -> dict[str, Any]:
    """Safely remove a worktree (unlinking symlinks/junctions first) and optionally its branch."""
    root = Path(repo_root).expanduser().resolve()
    wt = Path(worktree_path).expanduser().resolve()
    removed = False
    branch_deleted = False
    notes: list[str] = []

    if wt.exists():
        # Unlink any hydrated symlinks/junctions BEFORE git worktree remove touches the directory
        for rel in hydrated_symlinks or []:
            _unlink_link_or_junction(wt / rel)
        try:
            for child in wt.iterdir():
                if _is_link_or_junction(child):
                    _unlink_link_or_junction(child)
        except OSError:
            pass

    if root.exists():
        if wt.exists():
            res = _run_git(["worktree", "remove", "--force", str(wt)], cwd=root)
            if res.returncode == 0:
                removed = True
            else:
                notes.append(f"worktree remove: {res.stderr.strip() or res.stdout.strip()}")
        else:
            removed = True

        _run_git(["worktree", "prune"], cwd=root)

        if delete_branch and branch:
            if not branch.startswith(BRANCH_PREFIX):
                notes.append(f"Refused to delete non-flock branch {branch!r}")
            else:
                bres = _run_git(["branch", "-D", branch], cwd=root)
                if bres.returncode == 0:
                    branch_deleted = True
                else:
                    notes.append(f"branch -D: {bres.stderr.strip() or bres.stdout.strip()}")
    else:
        notes.append(f"repo_root missing: {root}")

    return {
        "removed": removed,
        "branch_deleted": branch_deleted,
        "worktree_path": str(wt),
        "branch": branch,
        "notes": notes,
    }
