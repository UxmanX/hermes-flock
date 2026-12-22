"""Shared pytest fixtures for hermes-flock (zero network, zero host Hermes dependencies)."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from hermes_flock.config import FlockConfig, hidden_subprocess_kwargs
from hermes_flock.runner import FlockRunner

REPO_ROOT = Path(__file__).resolve().parent.parent


def run_hidden(
    cmd: list[str],
    *,
    cwd: str | Path | None = None,
    env: dict[str, str] | None = None,
    input_text: str | None = None,
    timeout: float = 30.0,
) -> subprocess.CompletedProcess[str]:
    """Run a subprocess silently (CREATE_NO_WINDOW on Windows) with UTF-8 decoding."""
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        input=input_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        **hidden_subprocess_kwargs(env=env),
    )


@pytest.fixture()
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Path]:
    """Isolate all Hermes & hermes-flock environment variables inside ``tmp_path``."""
    hermes_home = tmp_path / "hermes_home"
    roaming_dir = tmp_path / "hermes_roaming"
    state_dir = tmp_path / "flock_state"
    worktree_dir = tmp_path / "flock_worktrees"

    hermes_home.mkdir(parents=True, exist_ok=True)
    roaming_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)
    worktree_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setenv("HERMES_ROAMING_DIR", str(roaming_dir))
    monkeypatch.setenv("HERMES_FLOCK_STATE_DIR", str(state_dir))
    monkeypatch.setenv("HERMES_FLOCK_WORKTREE_DIR", str(worktree_dir))
    monkeypatch.delenv("HERMES_FLOCK_STATE_PATH", raising=False)
    monkeypatch.delenv("HERMES_FLOCK_LIVE_PATH", raising=False)
    monkeypatch.delenv("HERMES_FLOCK_CONFIG", raising=False)
    monkeypatch.delenv("HERMES_FLOCK_MOCK", raising=False)
    monkeypatch.delenv("HERMES_EXE", raising=False)

    return {
        "hermes_home": hermes_home,
        "roaming_dir": roaming_dir,
        "state_dir": state_dir,
        "worktree_dir": worktree_dir,
    }


def _create_state_db(db_path: Path, profile_label: str) -> None:
    """Create a synthetic Hermes SQLite ``state.db`` with sessions and messages."""
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
            CREATE TABLE sessions (
                id TEXT PRIMARY KEY,
                title TEXT,
                model TEXT,
                billing_provider TEXT,
                source TEXT,
                created_source TEXT,
                cwd TEXT,
                git_branch TEXT,
                message_count INTEGER DEFAULT 0,
                tool_call_count INTEGER DEFAULT 0,
                input_tokens INTEGER DEFAULT 0,
                output_tokens INTEGER DEFAULT 0,
                cache_read_tokens INTEGER DEFAULT 0,
                reasoning_tokens INTEGER DEFAULT 0,
                estimated_cost_usd REAL,
                started_at REAL,
                last_activity_at REAL,
                ended_at REAL,
                end_reason TEXT,
                archived INTEGER DEFAULT 0,
                pinned INTEGER DEFAULT 0,
                hidden INTEGER DEFAULT 0
            );
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT,
                tool_name TEXT,
                tool_call_id TEXT,
                tool_calls TEXT,
                timestamp REAL,
                finish_reason TEXT,
                active INTEGER DEFAULT 1
            );
            """
        )
        now = time.time()
        sid_main = f"sess-{profile_label}-alpha123"
        sid_arch = f"sess-{profile_label}-arch999"
        conn.execute(
            """
            INSERT INTO sessions (
                id, title, model, billing_provider, source, created_source, cwd, git_branch,
                message_count, tool_call_count, input_tokens, output_tokens,
                started_at, last_activity_at, archived, pinned, hidden
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sid_main,
                f"Architecture Review ({profile_label})",
                "claude-opus-4",
                "anthropic",
                "tool",
                "tool",
                "/workspace/demo-app",
                "main",
                2,
                1,
                1200,
                450,
                now - 60,
                now - 10,
                0,
                1,
                0,
            ),
        )
        conn.execute(
            """
            INSERT INTO sessions (
                id, title, model, billing_provider, source, created_source, cwd, git_branch,
                message_count, started_at, last_activity_at, archived, pinned, hidden
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sid_arch,
                "Old Archived Thread",
                "gpt-5",
                "openai",
                "cli",
                "cli",
                "/workspace/archive",
                "old",
                1,
                now - 3600,
                now - 3500,
                1,
                0,
                0,
            ),
        )
        conn.execute(
            """
            INSERT INTO messages (session_id, role, content, timestamp, finish_reason, active)
            VALUES (?, 'user', ?, ?, NULL, 1)
            """,
            (sid_main, "Evaluate token bucket concurrency invariants.", now - 55),
        )
        conn.execute(
            """
            INSERT INTO messages (
                session_id, role, content, tool_name, tool_call_id, timestamp, finish_reason, active
            ) VALUES (?, 'assistant', ?, 'inspect_code', 'tc-1', ?, 'stop', 1)
            """,
            (
                sid_main,
                f"Verified concurrency safety for {profile_label} profile with monotonic clock.",
                now - 15,
            ),
        )
        conn.commit()
    finally:
        conn.close()


@pytest.fixture()
def synthetic_hermes_home(isolated_env: dict[str, Path]) -> dict[str, Any]:
    """Build synthetic multi-profile Hermes configs (including fake secrets to verify redaction) & state.db."""
    home = isolated_env["hermes_home"]
    roaming = isolated_env["roaming_dir"]

    # Active profile points to 'default'
    (roaming / "active-profile.json").write_text(
        json.dumps({"defaultRoute": {"profile": "default"}}, indent=2),
        encoding="utf-8",
    )

    # Default profile config.yaml with multiple families + sensitive keys to test strict redaction
    default_yaml = """\
model:
  default: claude-opus-4
  provider: anthropic_main
  api_key: sk-secret-top-level-key
  aliases:
    quick-claude: claude-haiku-4
agent:
  reasoning_effort: high
terminal:
  cwd: /workspace/demo-app
plugins:
  enabled:
    - hermes-acp
    - git-tools
providers:
  anthropic_main:
    name: Anthropic Direct
    api_mode: messages
    base_url: https://user:supersecret@api.anthropic.example/v1?api_key=leakme&region=us
    api_key: sk-ant-should-never-appear
    auth_token: tok-should-never-appear
    client_secret: sec-should-never-appear
    models:
      claude-opus-4:
        context_length: 200000
        supports_vision: true
        provider_password: hidden-password
      claude-haiku-4:
        context_length: 200000
        supports_vision: true
  openai_main:
    name: OpenAI Direct
    api_mode: responses
    base_url: https://api.openai.example/v1?access_token=topsecret
    bearer_token: bearer-should-never-appear
    models:
      - id: gpt-5
        context_length: 400000
        supports_vision: true
        cookie_jar: hidden-cookie
      - id: gpt-5-mini
        context_length: 200000
        supports_vision: true
  deepseek_direct:
    name: DeepSeek API
    base_url: https://api.deepseek.example/v1
    credential_blob: cred-never-appear
    models:
      deepseek-r1:
        context_length: 128000
        supports_vision: false
model_aliases:
  opus:
    model: claude-opus-4
    provider: anthropic_main
    api_key: alias-secret-leak
  coder:
    model: gpt-5
    provider: openai_main
  reasoner-ds:
    model: deepseek-r1
    provider: deepseek_direct
fallback_providers:
  - provider: openai_main
    api_key: fallback-secret-leak
    model: gpt-5-mini
delegation:
  backends:
    model_map:
      default: coder
      options:
        - name: fast-helper
          model: gpt-5-mini
          provider: openai_main
          reasoning_effort: low
          description: Fast helper route
          secret_header: delegate-secret-leak
"""
    (home / "config.yaml").write_text(default_yaml, encoding="utf-8")
    (home / "provider_models_cache.json").write_text(
        json.dumps(
            {
                "google_ai": {
                    "models": [
                        {
                            "id": "gemini-2.5-pro",
                            "context_length": 1_000_000,
                            "supports_vision": True,
                        },
                        {
                            "id": "gemini-2.5-flash",
                            "context_length": 1_000_000,
                            "supports_vision": True,
                        },
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    _create_state_db(home / "state.db", "default")

    # Secondary named profile 'lab' with Google, xAI, and local Ollama models
    lab_dir = home / "profiles" / "lab"
    lab_dir.mkdir(parents=True, exist_ok=True)
    lab_yaml = """\
model:
  default: gemini-2.5-pro
  provider: google_vertex
providers:
  google_vertex:
    name: Google Gemini
    base_url: https://generativelanguage.googleapis.example/v1
    api_key: gcp-secret-never-appear
    models:
      gemini-2.5-pro:
        context_length: 1000000
        supports_vision: true
  xai_direct:
    name: xAI
    base_url: https://api.x.ai/v1
    models:
      grok-3:
        context_length: 131072
        supports_vision: true
  ollama:
    name: Local Ollama
    base_url: http://127.0.0.1:11434/v1
    models:
      ollama/qwen2.5-coder:
        context_length: 65536
        supports_vision: false
model_aliases:
  grok-lab:
    model: grok-3
    provider: xai_direct
  local-coder:
    model: ollama/qwen2.5-coder
    provider: ollama
"""
    (lab_dir / "config.yaml").write_text(lab_yaml, encoding="utf-8")
    _create_state_db(lab_dir / "state.db", "lab")

    return {
        "local_home": home,
        "roaming_dir": roaming,
        "state_dir": isolated_env["state_dir"],
        "worktree_dir": isolated_env["worktree_dir"],
        "default_session_id": "sess-default-alpha123",
        "lab_session_id": "sess-lab-alpha123",
    }


@pytest.fixture()
def temp_git_repo(tmp_path: Path) -> Path:
    """Create a clean temporary git repository with an initial commit and helper files."""
    repo = tmp_path / "sample_repo"
    repo.mkdir(parents=True, exist_ok=True)

    run_hidden(["git", "init", "-b", "main"], cwd=repo)
    run_hidden(["git", "config", "user.name", "Test Author"], cwd=repo)
    run_hidden(["git", "config", "user.email", "test@example.com"], cwd=repo)

    (repo / "README.md").write_text("# Sample Repo\n\nBaseline test repository.\n", encoding="utf-8")
    (repo / "app.py").write_text(
        '"""Baseline application module."""\n\n'
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n",
        encoding="utf-8",
    )
    (repo / ".gitignore").write_text(".venv/\n.env\n__pycache__/\n", encoding="utf-8")

    # Add untracked dependency directory & env file for hydration tests
    venv_dir = repo / ".venv"
    venv_dir.mkdir()
    (venv_dir / "marker.txt").write_text("venv-hydrated-ok\n", encoding="utf-8")
    (repo / ".env").write_text("APP_MODE=test\n", encoding="utf-8")

    res_add = run_hidden(["git", "add", "README.md", "app.py", ".gitignore"], cwd=repo)
    assert res_add.returncode == 0, res_add.stderr
    res_commit = run_hidden(["git", "commit", "-m", "chore: initial baseline"], cwd=repo)
    assert res_commit.returncode == 0, res_commit.stderr

    return repo


@pytest.fixture()
def mock_runner(isolated_env: dict[str, Path]) -> FlockRunner:
    """Create an isolated ``FlockRunner(backend='mock')`` bound strictly to ``tmp_path``."""
    cfg = FlockConfig(
        hermes_home=str(isolated_env["hermes_home"]),
        backend="mock",
        state_dir=str(isolated_env["state_dir"]),
    )
    return FlockRunner(
        config=cfg,
        backend="mock",
        state_path=isolated_env["state_dir"] / "flock_state.json",
        live_path=isolated_env["state_dir"] / "flock_live.json",
        local_home=isolated_env["hermes_home"],
        roaming_dir=isolated_env["roaming_dir"],
        worktree_base=isolated_env["worktree_dir"],
        reconcile=False,
    )


@pytest.fixture()
def python_exe() -> str:
    """Return the active Python interpreter path for deterministic verify commands."""
    return sys.executable
