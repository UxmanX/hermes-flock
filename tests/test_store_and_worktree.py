"""Tests for BridgeRegistry locking/recovery, LiveTelemetryStore ETag/fencing, RO state.db, and git worktrees."""

from __future__ import annotations

import os
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from conftest import run_hidden

from hermes_flock.store import (
    BridgeRegistry,
    CorruptRegistryError,
    InterProcessFileLock,
    LiveTelemetryStore,
    find_session_across_profiles,
    get_latest_assistant_reply,
    query_hermes_sessions,
    read_hermes_session,
)
from hermes_flock.worktree import (
    BRANCH_PREFIX,
    create_worktree,
    inspect_worktree,
    merge_worktree_branch,
    remove_worktree,
)


def test_bridge_registry_atomic_locking_and_corrupt_backup(tmp_path: Path) -> None:
    state_path = tmp_path / "state" / "flock_state.json"
    reg = BridgeRegistry(state_path=state_path)

    # Concurrent multi-threaded upserts must remain consistent with zero lost writes
    def _upsert(idx: int) -> None:
        reg.upsert_worker(
            {
                "worker_id": f"hw-{idx:03d}",
                "name": f"worker-{idx}",
                "status": "idle",
                "created_at": time.time() + idx * 0.001,
                "updated_at": time.time() + idx * 0.001,
            }
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(_upsert, range(12)))

    workers = reg.list_workers()
    assert len(workers) == 12
    assert reg.find_worker("worker-5")["worker_id"] == "hw-005"

    # Swarm + #seq board posting
    reg.create_swarm({"swarm_id": "swarm-1", "title": "Test Swarm", "status": "running", "created_at": time.time()})
    m1 = reg.post_board("swarm-1", sender="coordinator", text="Start")
    m2 = reg.post_board("swarm-1", sender="worker-1", text="@worker-2 handoff")
    assert m1 is not None and m1["seq"] == 1
    assert m2 is not None and m2["seq"] == 2
    assert len(reg.read_board("swarm-1", since_seq=1)) == 1

    # Corrupt JSON triggers CorruptRegistryError AND creates a .corrupt.* backup file
    state_path.write_text("{corrupt-json-payload", encoding="utf-8")
    with pytest.raises(CorruptRegistryError):
        BridgeRegistry(state_path=state_path)

    backups = list(state_path.parent.glob("flock_state.json.corrupt.*"))
    assert len(backups) == 1
    assert backups[0].read_text(encoding="utf-8") == "{corrupt-json-payload"


def test_stale_file_lock_recovery(tmp_path: Path) -> None:
    lock_path = tmp_path / "test.lock"
    # Write a provably dead PID into lock file
    lock_path.write_text("999999:1000\n", encoding="utf-8")
    with InterProcessFileLock(lock_path, timeout=1.0, stale_after=0.0):
        pass
    raw = lock_path.read_text(encoding="utf-8").strip()
    assert raw.startswith(f"{os.getpid()}:")


def test_live_telemetry_store_etag_and_fencing(tmp_path: Path) -> None:
    live_path = tmp_path / "flock_live.json"
    store = LiveTelemetryStore(live_path=live_path, throttle_seconds=0.0)

    store.upsert_run(
        "swarm-live-1",
        {"mode": "race", "title": "Rate Limiter Race", "status": "running", "backend": "mock"},
    )
    store.append_board_message("swarm-live-1", {"sender": "coordinator", "text": "Go"})
    store.record_diff("swarm-live-1", "Candidate A", {"files_changed": 1, "insertions": 15, "deletions": 2})
    store.record_verdict("swarm-live-1", {"kind": "race", "status": "WINNER", "winner_label": "Candidate A"})
    store.record_timing("swarm-live-1", "racers_ms", 120)

    snap1, etag1 = store.read_snapshot_with_etag()
    snap2, etag2 = store.read_snapshot_with_etag()
    assert etag1 == etag2
    assert etag1.startswith('"') and etag1.endswith('"')
    assert snap1["active_run_id"] == "swarm-live-1"
    assert snap2["runs"]["swarm-live-1"]["verdict"]["winner_label"] == "Candidate A"

    # Publish newer turn, then attempt stale older turn publish (must be fenced/rejected)
    t_now = time.time()
    ok_new = store.publish(
        "hw-fence",
        {
            "orchestration_run_id": "swarm-live-1",
            "turn_run_id": "turn-new",
            "turn_started_at": t_now + 10.0,
            "name": "builder",
            "model": "gpt-5",
            "status": "idle",
            "last_response": "new response",
        },
        force=True,
    )
    assert ok_new is True

    ok_stale = store.publish(
        "hw-fence",
        {
            "orchestration_run_id": "swarm-live-1",
            "turn_run_id": "turn-old",
            "turn_started_at": t_now,
            "name": "builder",
            "model": "gpt-5",
            "status": "running",
            "last_response": "stale overwrite attempt",
        },
        force=True,
    )
    assert ok_stale is False
    workers_map = store.read_all()
    assert workers_map["hw-fence"]["last_response"] == "new response"

    # ETag must change after state mutation
    store.update_run("swarm-live-1", status="completed", finished_at=time.time())
    _snap3, etag3 = store.read_snapshot_with_etag()
    assert etag3 != etag1


def test_readonly_sqlite_state_db_reader(synthetic_hermes_home: dict[str, Any]) -> None:
    home = synthetic_hermes_home["local_home"]
    default_sid = synthetic_hermes_home["default_session_id"]
    lab_sid = synthetic_hermes_home["lab_session_id"]

    sessions = query_hermes_sessions("default", local_home=home)
    assert len(sessions) == 1
    assert sessions[0]["session_id"] == default_sid

    all_sessions = query_hermes_sessions("default", include_archived=True, local_home=home)
    assert len(all_sessions) == 2

    transcript = read_hermes_session("default", default_sid[:18], local_home=home)
    assert transcript["session_id"] == default_sid
    assert transcript["total_messages"] == 2
    assert len(transcript["messages"]) == 2
    assert transcript["messages"][1]["tool_name"] == "inspect_code"

    found = find_session_across_profiles(lab_sid[:14], local_home=home)
    assert found == ("lab", lab_sid)

    reply = get_latest_assistant_reply("lab", lab_sid, local_home=home)
    assert reply is not None
    assert "lab profile" in reply

    # Verify read-only connection strictly forbids writes
    db_path = home / "state.db"
    uri = db_path.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        conn.execute("PRAGMA query_only = ON")
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM sessions")
    finally:
        conn.close()


def test_worktree_create_hydrate_diff_merge_and_remove(
    temp_git_repo: Path,
    tmp_path: Path,
) -> None:
    wt_base = tmp_path / "worktrees"
    info = create_worktree(
        temp_git_repo,
        "racer-alpha",
        worktree_base=wt_base,
        symlink_deps=[".venv"],
        copy_files=[".env"],
    )
    wt_path = Path(info.worktree_path)
    assert wt_path.is_dir()
    assert info.branch.startswith(BRANCH_PREFIX)
    assert len(info.base_sha) >= 7

    # Dependency hydration: .venv linked/junctioned and .env copied
    assert ".venv" in info.hydrated_symlinks
    assert (wt_path / ".venv" / "marker.txt").read_text(encoding="utf-8").strip() == "venv-hydrated-ok"
    assert ".env" in info.copied_files
    assert (wt_path / ".env").read_text(encoding="utf-8").strip() == "APP_MODE=test"

    # Make tracked edit + untracked file inside isolated worktree
    (wt_path / "app.py").write_text(
        '"""Baseline application module."""\n\n'
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n\n"
        "def mul(a: int, b: int) -> int:\n"
        "    return a * b\n",
        encoding="utf-8",
    )
    (wt_path / "feature_new.py").write_text("VALUE = 42\n", encoding="utf-8")

    diff = inspect_worktree(
        wt_path,
        base_sha=info.base_sha,
        ignore_untracked=[*info.hydrated_symlinks, *info.copied_files],
    )
    assert diff.exists is True
    assert "def mul" in diff.unified_diff
    assert "feature_new.py" in diff.untracked_files
    assert ".env" not in diff.untracked_files
    assert ".venv" not in diff.untracked_files
    assert diff.files_changed >= 2
    assert diff.insertions >= 4

    # Merge winning branch cleanly into base repository and clean up worktree
    merge_res = merge_worktree_branch(
        temp_git_repo,
        info.branch,
        strategy="merge",
        base_sha=info.base_sha,
        worktree_path=wt_path,
        cleanup_after=True,
        exclude_paths=[*info.hydrated_symlinks, *info.copied_files],
    )
    assert merge_res.merged is True, merge_res.error
    assert merge_res.merged_sha is not None
    assert "def mul" in (temp_git_repo / "app.py").read_text(encoding="utf-8")
    assert (temp_git_repo / "feature_new.py").is_file()
    assert not wt_path.exists()
    # Original repo .venv must remain completely intact after symlink/junction unlinking
    assert (temp_git_repo / ".venv" / "marker.txt").read_text(encoding="utf-8").strip() == "venv-hydrated-ok"

    # Explicit remove_worktree refuses to delete non-flock branches
    info2 = create_worktree(temp_git_repo, "racer-beta", worktree_base=wt_base)
    rm_non_flock = remove_worktree(
        temp_git_repo,
        info2.worktree_path,
        branch="main",
        delete_branch=True,
    )
    assert rm_non_flock["removed"] is True
    assert rm_non_flock["branch_deleted"] is False
    assert any("Refused" in n for n in rm_non_flock["notes"])

    # Clean up the leftover hermes-flock branch from info2
    run_hidden(["git", "branch", "-D", info2.branch], cwd=temp_git_repo)
