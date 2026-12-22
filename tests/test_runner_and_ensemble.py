"""End-to-end tests for FlockRunner and all 5 orchestration topologies using backend='mock'."""

from __future__ import annotations

from pathlib import Path

from hermes_flock.ensemble import (
    merge_race_winner,
    run_build_verify,
    run_code_race,
    run_council,
    run_flock,
    run_flock_loop,
)
from hermes_flock.runner import (
    FlockRunner,
    build_chat_argv,
    parse_session_id_from_stderr,
    parse_stream_json_line,
)


def test_runner_argv_and_stream_helpers() -> None:
    create_argv = build_chat_argv(
        hermes_exe="hermes",
        profile="lab",
        cwd="/workspace",
        source="tool",
        model="claude-opus-4",
        reasoning="high",
        toolsets=["file", "git"],
        max_turns=8,
    )
    assert create_argv[:3] == ["hermes", "-p", "lab"]
    assert "--query-file" in create_argv and "--oneshot" in create_argv
    assert "--resume" not in create_argv

    # Resume argv MUST strip creation-only flags
    resume_argv = build_chat_argv(
        hermes_exe="hermes",
        profile="lab",
        session_id="sess-12345",
        model="claude-opus-4",
        source="cli",
    )
    assert "--resume" in resume_argv
    assert "sess-12345" in resume_argv
    assert "-m" not in resume_argv
    assert "--source" not in resume_argv

    assert parse_stream_json_line('{"type":"init","model":"gpt-5"}') == {"type": "init", "model": "gpt-5"}
    assert parse_stream_json_line("not json") is None
    assert parse_session_id_from_stderr("Session: sess-abc-999") == "sess-abc-999"
    assert parse_session_id_from_stderr("Session: failed") is None


def test_topology_1_council_blind_anonymization_and_verdict(mock_runner: FlockRunner) -> None:
    res = run_council(
        "Should we use Postgres SKIP LOCKED or NATS JetStream for job queues?",
        runner=mock_runner,
        preset="balanced",
        shuffle=True,
        shuffle_seed=42,
        ephemeral=True,
    )
    assert res["mode"] == "council"
    assert res["backend"] == "mock"
    assert res["judge_prompt_anonymized"] is True
    assert res["winner"] in res["model_map"]
    assert res["winner_model"] is not None
    assert res["winner_family"] is not None
    assert len(res["model_map"]) == 3
    assert len(res["ranking"]) == 3
    assert res["synthesized_plan"]

    # Confirm blind anonymization stripped model/family brand strings before judge saw proposals
    for label, entry in res["anonymized_map"].items():
        anon_text = entry["anonymized_response"].lower()
        assert "[redacted-model]" in anon_text
        for brand in ("claude-opus-4", "gpt-5", "deepseek-r1", "anthropic", "openai"):
            assert brand not in anon_text, f"{label} leaked brand token {brand!r}"

    # Verify telemetry snapshot persisted run + verdict + board
    snap = mock_runner.live_store.read_snapshot()
    run_rec = snap["runs"][res["run_id"]]
    assert run_rec["status"] == "completed"
    assert run_rec["verdict"]["kind"] == "council"
    assert run_rec["verdict"]["winner_label"] == res["winner"]
    assert len(run_rec["board"]) >= 2


def test_topology_2_code_race_worktrees_verify_judge_and_merge(
    mock_runner: FlockRunner,
    temp_git_repo: Path,
    python_exe: str,
) -> None:
    verify_cmd = f'"{python_exe}" -c "import glob, py_compile; files = glob.glob(\'flock_candidate_*.py\'); assert files; [py_compile.compile(f, doraise=True) for f in files]; print(\'OK\', len(files))"'
    res = run_code_race(
        "Implement deterministic token-bucket limiter module.",
        repo_dir=temp_git_repo,
        runner=mock_runner,
        preset="balanced",
        verify_cmd=verify_cmd,
        symlink_deps=[".venv"],
        copy_env=True,
        auto_merge=False,
        cleanup_losers=False,
        ephemeral=True,
    )
    assert res["mode"] == "race"
    assert res["backend"] == "mock"
    assert res["winner_label"] in res["candidates"]
    assert res["winner_branch"] is not None
    assert res["winner_worktree_path"] is not None
    assert res["merge_command"] == f"hermes-flock merge {res['winner']['worker_id']}"
    assert len(res["candidates"]) == 2

    # Every mock candidate created real git diffs and passed the real verify_cmd
    for label, cand in res["candidates"].items():
        assert cand["files_changed"] >= 1, f"{label} had no file changes"
        assert cand["insertions"] >= 10
        assert cand["verify"] is not None
        assert cand["verify"]["passed"] is True, cand["verify"]
        assert cand["verify"]["exit_code"] == 0
        assert Path(cand["worktree_path"]).is_dir()

    # LiveTelemetryStore recorded diffs and verdict
    snap = mock_runner.live_store.read_snapshot()
    run_rec = snap["runs"][res["run_id"]]
    assert len(run_rec["diffs"]) == 2
    assert run_rec["verdict"]["kind"] == "race"
    assert run_rec["verdict"]["winner_label"] == res["winner_label"]

    # Merge winning candidate by swarm_id (even after ephemeral=True session cleanup!)
    merged = merge_race_winner(
        res["swarm_id"],
        runner=mock_runner,
        strategy="merge",
        cleanup_after=True,
    )
    assert merged["merged"] is True, merged
    assert merged["merged_sha"] is not None
    # Verify the candidate Python file landed in the base repo
    landed = list(temp_git_repo.glob("flock_candidate_*.py"))
    assert len(landed) >= 1


def test_topology_3_build_verify_cross_family_audit_and_fix_loop(
    mock_runner: FlockRunner,
    temp_git_repo: Path,
    python_exe: str,
) -> None:
    verify_cmd = f'"{python_exe}" -c "import app; assert app.add(2, 3) == 5"'
    # MOCK_FAIL_ROUND_1 forces Round 1 verifier FAIL, triggering automated --resume fix round -> Round 2 PASS
    res = run_build_verify(
        "Harden input validation edge cases. MOCK_FAIL_ROUND_1",
        runner=mock_runner,
        cwd=str(temp_git_repo),
        builder="gpt-5",
        verifier="gpt-5-mini",  # Same family as builder; enforce_cross_family MUST pick a different family!
        scout=True,
        enforce_cross_family=True,
        verify_cmd=verify_cmd,
        max_fix_rounds=2,
        ephemeral=True,
    )
    assert res["mode"] == "build_verify"
    assert res["cross_family"] is True
    assert res["verifier_family"] != res["builder"]["family"]
    assert any("enforced cross-family separation" in w for w in res["warnings"])
    assert res["scout"] is not None
    assert res["fix_rounds_executed"] == 1
    assert len(res["rounds"]) == 2
    assert res["rounds"][0]["verifier"]["verdict"] == "FAIL"
    assert res["rounds"][1]["verifier"]["verdict"] == "PASS"
    assert res["verdict"] == "PASS"
    assert res["builder"]["turn_count"] == 2


def test_topology_4_flock_loop_mentions_and_standby_wakeup(
    mock_runner: FlockRunner,
    tmp_path: Path,
) -> None:
    workers = [
        {
            "name": "builder",
            "role": "builder",
            "brief": "Draft the migration plan and hand off to @reviewer for edge-case checks.",
        },
        {
            "name": "reviewer",
            "role": "verifier",
            "brief": "Audit edge cases when woken by @builder.",
            "standby": True,
        },
    ]
    res = run_flock_loop(
        title="Mock Handoff Loop",
        goal="Draft and verify zero-downtime migration plan.",
        workers=workers,
        runner=mock_runner,
        default_cwd=str(tmp_path),
        max_rounds=4,
        ephemeral=False,
    )
    assert res["mode"] == "flock_loop"
    assert res["stop_reason"] == "completed"
    assert res["rounds_executed"] >= 2
    assert "reviewer" in res["standby_activated"]
    assert res["standby_unused"] == []
    assert res["failed_workers"] == []

    # Board must contain #seq handoff to @reviewer and [done] from reviewer
    board_kinds = [m["kind"] for m in res["board"]]
    assert "handoff" in board_kinds
    assert "done" in board_kinds


def test_topology_5_flock_fanout_and_synthesis(
    mock_runner: FlockRunner,
    tmp_path: Path,
) -> None:
    tasks = [
        {"name": "slice-api", "role": "architect", "prompt": "Analyze API boundary invariants."},
        {"name": "slice-perf", "role": "fast", "prompt": "Analyze hot-path latency budgets."},
    ]
    res = run_flock(
        title="Parallel Architecture Audit",
        tasks=tasks,
        runner=mock_runner,
        default_cwd=str(tmp_path),
        synthesize=True,
        ephemeral=True,
        wait=True,
    )
    assert res["mode"] == "flock"
    assert len(res["completed"]) == 2
    assert res["still_running"] == []
    assert res["timed_out"] is False
    assert res["synthesis"] is not None
    assert res["synthesis"]["status"] == "idle"
    assert res["synthesis"]["summary"]
