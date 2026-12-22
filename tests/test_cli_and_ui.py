"""Tests for CLI subcommands (--json + --mock) and live HTTP UI server (including 304 ETag)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from hermes_flock.cli import main as cli_main
from hermes_flock.ui_server import serve_ui


def _run_cli_json(capsys: pytest.CaptureFixture[str], argv: list[str]) -> dict[str, Any]:
    rc = cli_main(argv)
    captured = capsys.readouterr()
    assert rc == 0, f"CLI failed ({rc}): stderr={captured.err}\nstdout={captured.out}"
    return json.loads(captured.out)


def test_cli_init_discover_roles_and_topologies_mock_json(
    isolated_env: dict[str, Path],
    temp_git_repo: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    python_exe: str,
) -> None:
    # 1. init
    out_toml = tmp_path / "cli_flock.toml"
    init_res = _run_cli_json(capsys, ["init", "-o", str(out_toml), "--mock", "--json"])
    assert init_res["created"] is True
    assert out_toml.is_file()

    # 2. discover
    disc_res = _run_cli_json(capsys, ["discover", "--mock", "--json"])
    assert disc_res["mock"] is True
    assert len(disc_res["all_models"]) >= 4

    # 3. roles
    roles_res = _run_cli_json(capsys, ["roles", "--mock", "--json"])
    assert roles_res["backend"] == "mock"
    role_names = {r["role"] for r in roles_res["roles"]}
    assert {"architect", "builder", "verifier", "scout"}.issubset(role_names)

    # 4. council
    council_res = _run_cli_json(
        capsys,
        ["council", "Compare SQLite WAL vs DuckDB for local telemetry.", "--preset", "fast", "--mock", "--json"],
    )
    assert council_res["mode"] == "council"
    assert council_res["winner"] in council_res["model_map"]

    # 5. race + merge
    verify_cmd = f'"{python_exe}" -c "import glob; assert glob.glob(\'flock_candidate_*.py\')"'
    race_res = _run_cli_json(
        capsys,
        [
            "race",
            "Create a deterministic candidate module.",
            "--repo",
            str(temp_git_repo),
            "--preset",
            "fast",
            "--verify-cmd",
            verify_cmd,
            "--mock",
            "--json",
        ],
    )
    assert race_res["mode"] == "race"
    assert race_res["winner_label"] is not None
    assert race_res["merge_command"].startswith("hermes-flock merge ")

    merge_res = _run_cli_json(
        capsys,
        ["merge", race_res["swarm_id"], "--cleanup", "--mock", "--json"],
    )
    assert merge_res["merged"] is True

    # 6. build-verify
    bv_res = _run_cli_json(
        capsys,
        [
            "build-verify",
            "Add defensive validation checks.",
            "--cwd",
            str(temp_git_repo),
            "--scout",
            "--mock",
            "--json",
        ],
    )
    assert bv_res["mode"] == "build_verify"
    assert bv_res["verdict"] == "PASS"
    assert bv_res["cross_family"] is True

    # 7. flock-loop
    workers_file = tmp_path / "workers.json"
    workers_file.write_text(
        json.dumps(
            [
                {"name": "builder", "role": "builder", "brief": "Build slice and ping @auditor."},
                {"name": "auditor", "role": "verifier", "brief": "Audit when pinged.", "standby": True},
            ]
        ),
        encoding="utf-8",
    )
    loop_res = _run_cli_json(
        capsys,
        [
            "flock-loop",
            "--title",
            "CLI Loop Check",
            "--goal",
            "Verify peer handoffs over CLI.",
            "--workers-file",
            str(workers_file),
            "--cwd",
            str(tmp_path),
            "--mock",
            "--json",
        ],
    )
    assert loop_res["mode"] == "flock_loop"
    assert loop_res["stop_reason"] == "completed"
    assert "auditor" in loop_res["standby_activated"]


def test_ui_http_server_routes_and_304_etag(isolated_env: dict[str, Path]) -> None:
    telemetry_path = isolated_env["state_dir"] / "flock_live.json"
    state_path = isolated_env["state_dir"] / "flock_state.json"

    server = serve_ui(
        telemetry_path=telemetry_path,
        state_path=state_path,
        host="127.0.0.1",
        port=0,
        demo=True,
        open_browser=False,
        blocking=False,
    )
    try:
        base_url = server.url
        assert server.bound_port > 0

        # GET / -> 200 HTML
        with urllib.request.urlopen(f"{base_url}/", timeout=5) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "hermes-flock" in html.lower() or "flock" in html.lower()

        # GET static assets -> 200
        for asset in ("/styles.css", "/app.js", "/logo.svg"):
            with urllib.request.urlopen(f"{base_url}{asset}", timeout=5) as resp:
                assert resp.status == 200
                assert len(resp.read()) > 50

        # GET /api/health -> 200 JSON
        with urllib.request.urlopen(f"{base_url}/api/health", timeout=5) as resp:
            assert resp.status == 200
            health = json.loads(resp.read().decode("utf-8"))
            assert health["ok"] is True
            assert health["mode"] == "demo"
            assert health["version"] == "0.1.0"

        # GET /api/snapshot -> 200 JSON + ETag
        with urllib.request.urlopen(f"{base_url}/api/snapshot", timeout=5) as resp:
            assert resp.status == 200
            etag = resp.headers.get("ETag")
            assert etag and etag.startswith('"')
            snap = json.loads(resp.read().decode("utf-8"))
            assert snap["demo"] is True
            assert len(snap["runs"]) >= 4
            assert len(snap["workers"]) >= 4

        # Conditional GET /api/snapshot with If-None-Match -> 304 Not Modified
        req = urllib.request.Request(f"{base_url}/api/snapshot", headers={"If-None-Match": etag})
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=5)
        assert exc_info.value.code == 304
        assert exc_info.value.headers.get("ETag") == etag

        # GET unknown route -> 404 JSON
        with pytest.raises(urllib.error.HTTPError) as not_found:
            urllib.request.urlopen(f"{base_url}/does-not-exist", timeout=5)
        assert not_found.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
