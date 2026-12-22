# Changelog

All notable changes to `hermes-flock` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-21

### Added
- **Cross-Platform Configuration & Hermes Catalog Discovery (`hermes_flock.config`, `hermes_flock.catalog`)**:
  - Automatic cross-platform Hermes Agent discovery (`HERMES_HOME`, `~/.hermes`, `%LOCALAPPDATA%\hermes`, XDG) and binary resolution (`hermes` / `hermes-agent` / `hermes.exe`).
  - Typed Pydantic v2 `FlockConfig` loader supporting `flock.toml` / `.hermes-flock.toml` via stdlib `tomllib` (Python 3.11+) and a built-in pure-Python TOML parser fallback (Python 3.10), plus `generate_starter_config()` / `write_starter_config()`.
  - Read-only multi-profile catalog discovery with automatic cross-profile routing (`profile="auto"`) and strict secret redaction (`key`, `secret`, `token`, `password`, `auth`, `cookie`, `credential`).
- **Dynamic Provider-Agnostic Role Router (`hermes_flock.roles`)**:
  - Automatic family inference across `anthropic`, `openai`, `google`, `deepseek`, `xai`, `meta`, `mistral`, `qwen`, `local`, and `other`.
  - 9 cognitive roles (`architect`, `builder`, `planner`, `reasoner`, `verifier`, `redteam`, `scout`, `fast`, `utility`), guaranteed different-family verifier selection (`pick_cross_family_verifier()`), prompt-budget checks, vision modality checks, and reasoning-effort guardrails.
- **Transactional Store, Live Telemetry & Git Worktrees (`hermes_flock.store`, `hermes_flock.worktree`, `hermes_flock.runner`)**:
  - Cross-platform inter-process file locking (`msvcrt` / `fcntl` with stale-PID recovery), atomic `BridgeRegistry`, fenced `LiveTelemetryStore` (`flock_live.json`), and read-only SQLite `state.db` transcript queries (`?mode=ro` + `PRAGMA query_only = ON`).
  - Isolated `git worktree` manager with verified `base_sha` unified diffs, untracked file previews, dependency hydration (`symlink_deps`, `copy_files`), and clean `merge_worktree_branch()` (`merge` or `cherry-pick`).
  - Silent Windows subprocess execution (`CREATE_NO_WINDOW` + hidden `STARTUPINFO`), image-verified process-tree cancellation, and a deterministic zero-API `MockBackend` (`--mock` / `HERMES_FLOCK_MOCK=1`) that performs real git worktree edits and full topology runs with zero API keys.
- **5 Zero-Daemon JIT Multi-Agent Topologies (`hermes_flock.ensemble`)**:
  - `run_council`: parallel cross-family proposals, blind anonymization (`Proposal A/B/C`), and independent Red-Team Judge synthesis.
  - `run_code_race` & `merge_race_winner`: Best-of-N coding in isolated git worktrees with deterministic `verify_cmd` execution, unified diff judging, and clean branch integration.
  - `run_build_verify`: optional Scout → Builder → deterministic verification → guaranteed different-family adversarial Reviewer → automated `--resume` fix loop.
  - `run_flock_loop`: autonomous peer-to-peer `@mention` swarm loop with standby specialists, `--resume` context continuity, `[done]` termination, and round/wall-clock guards.
  - `run_flock`: parallel fan-out across task slices with optional cross-family synthesis.
- **Zero-Dependency Standalone Live Web Dashboard & Antigravity Sidecar (`hermes_flock.ui_server`, `plugins/antigravity-sidecar/`)**:
  - Pure-Python stdlib `ThreadingHTTPServer` serving dark/light dashboard, adaptive polling, HTTP ETag `304 Not Modified`, built-in multi-family `--demo` preview, `#seq` `@mention` board feed, diff/verdict viewers, and Raw JSON inspector.
- **Agent-Native CLI (`hermes-flock` / `hflock`) & 12-Tool MCP Server (`hermes-flock-mcp`)**:
  - Unified argparse CLI with `--json` and `--mock` across `init`, `discover`, `roles`, `council`, `race`, `merge`, `build-verify`, `flock-loop`, `flock`, `spawn`, `send`, `status`, `wait`, `cancel`, `switch-model`, `sessions`, `worktree`, and `ui`.
  - TDQS Grade-A MCP server supporting `FastMCP` (`mcp` 1.x), `MCPServer` (`mcp` 2.x), and a zero-dependency pure-Python stdlib JSON-RPC 2.0 fallback with 100% parameter description coverage and explicit MCP `ToolAnnotations` on all 12 tools.
- **Container, CI/CD & Agent Discovery**:
  - Root `Dockerfile`, `server.json` (`io.github.UxmanX/hermes-flock`), `glama.json`, `smithery.yaml`, `.claude-plugin/` marketplace manifests, `SKILL.md` / `skills/hermes-flock/SKILL.md`, `AGENTS.md`, `llms.txt`, `docs/mcp-setup.md`, and cross-OS GitHub Actions CI + PyPI/MCP Registry OIDC publish workflows.
