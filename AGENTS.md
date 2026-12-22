# AGENTS.md — Machine-Readable Guide to `hermes-flock`

This file provides a concise technical map of `hermes-flock` v0.1.0 for AI coding agents, autonomous workflows, and contributors.

## Purpose

`hermes-flock` is an MIT-licensed Python 3.10+ zero-daemon JIT multi-agent orchestrator for Hermes Agent. It coordinates heterogeneous LLM families across five orchestration topologies (`council`, `race`, `build-verify`, `flock-loop`, `flock`), manages isolated git worktrees with dependency hydration and clean branch merging, ships a standalone zero-dependency local Web Dashboard + Antigravity sidecar, exposes a `--json` CLI (`hermes-flock` / `hflock`), and provides a 12-tool TDQS Grade-A MCP server (`hermes-flock-mcp`).

## Package Layout

```text
hermes-flock/
├── src/hermes_flock/
│   ├── __init__.py          # Public API re-exports & __version__ ("0.1.0")
│   ├── config.py            # Cross-platform Hermes home/binary discovery, flock.toml loader (tomllib + 3.10 fallback), CREATE_NO_WINDOW helper
│   ├── catalog.py           # Read-only Hermes profile & model discovery with strict secret redaction & profile="auto" routing
│   ├── roles.py             # Dynamic model-family inference, 9 cognitive roles, guaranteed cross-family verifier picker, prompt/vision guards
│   ├── store.py             # Cross-platform msvcrt/fcntl locks, atomic BridgeRegistry, fenced LiveTelemetryStore, RO SQLite state.db reader
│   ├── worktree.py          # Isolated git worktrees, base_sha diffs, symlink/copy hydration, merge_worktree_branch, safe removal
│   ├── runner.py            # JIT Hermes CLI stream-json runner, --resume follow-ups, process-tree cancel, deterministic MockBackend
│   ├── ensemble.py          # 5 topologies: run_council, run_code_race, merge_race_winner, run_build_verify, run_flock_loop, run_flock
│   ├── ui_server.py         # Zero-dep stdlib ThreadingHTTPServer dashboard (ETag 304, /api/snapshot, /api/health, --demo mode)
│   ├── static/              # Zero-CDN dashboard assets (index.html, styles.css, app.js, logo.svg)
│   ├── cli.py               # `hermes-flock` / `hflock` CLI (18 subcommands, all supporting --json & --mock)
│   └── mcp_server.py        # `hermes-flock-mcp` 12-tool FastMCP/MCPServer + zero-dep stdlib JSON-RPC 2.0 stdio fallback
├── plugins/
│   └── antigravity-sidecar/ # Native Antigravity sidecar bundle for embedded live flock_board pane
├── examples/
│   ├── flock.toml           # Annotated starter configuration
│   └── workers_demo.json    # Multi-family flock-loop worker roster with standby specialist
├── docs/
│   ├── mcp-setup.md         # Copy-paste MCP configs for Claude Code, Desktop, Cursor, VS Code, Windsurf, Antigravity, Hermes
│   └── assets/
│       ├── flock_board_showcase.png  # Live dark-mode dashboard showcase
│       └── topologies_overview.png   # Four core JIT orchestration topologies diagram
├── SKILL.md                 # Root Agent Skill definition (`npx skills add UxmanX/hermes-flock`)
├── skills/hermes-flock/SKILL.md  # Bundled plugin Agent Skill (byte-identical to SKILL.md)
├── .claude-plugin/          # Claude Code plugin & marketplace manifests
├── server.json              # Official MCP Registry manifest (`io.github.UxmanX/hermes-flock`)
├── glama.json / smithery.yaml  # MCP directory indexing manifests
├── Dockerfile               # Portable python:3.12-slim + git container running hermes-flock-mcp
└── tests/                   # Offline pytest test suite (zero live API calls)
```

## CLI Contract (`hermes-flock` / `hflock`)

Pass `--json` for structured machine-readable stdout and `--mock` (or `HERMES_FLOCK_MOCK=1`) for deterministic zero-API execution:

| Command | Purpose |
| --- | --- |
| `hermes-flock init [-o flock.toml]` | Write starter `flock.toml` tailored to discovered Hermes catalog |
| `hermes-flock discover [--profile ...] --json` | Read local Hermes profiles, aliases, providers, and delegation routes (secrets redacted; alias: `models`) |
| `hermes-flock roles --json` | Show dynamic cognitive role matrix across inferred model families |
| `hermes-flock council "<q>" [--preset ...] --json` | Run cross-family blind council with shuffled anonymized proposals & Red-Team Judge |
| `hermes-flock race "<task>" --repo . [--verify-cmd ...] --json` | Run Best-of-N coding in isolated git worktrees with verification & blind diff judging |
| `hermes-flock merge <target> [--strategy ...] [--cleanup] --json` | Merge or cherry-pick a winning race worktree branch into its base repository |
| `hermes-flock build-verify "<task>" [--scout] [--worktree] [--verify-cmd ...] --json` | Scout → Builder → deterministic verify → cross-family Reviewer → `--resume` fix loop |
| `hermes-flock flock-loop --title ... --goal ... --workers-file ... --json` | Autonomous `@mention` peer swarm loop with standby specialists (alias: `swarm-loop`) |
| `hermes-flock flock --title ... --tasks-file ... [--synthesize] --json` | Parallel fan-out of task slices with optional synthesis (alias: `swarm`) |
| `hermes-flock spawn "<prompt>" [--role ...] [--worktree] [--wait] --json` | Start a single JIT worker session |
| `hermes-flock send <target> "<prompt>" [--wait] --json` | Deliver follow-up prompt to an existing worker via `--resume` |
| `hermes-flock status [--worker ...] [--swarm ...] --json` | Inspect live workers, swarms, token usage, and `#seq` board |
| `hermes-flock wait [targets...] [--swarm ...] [--mode any\|all] --json` | Block until worker(s) or swarm complete |
| `hermes-flock cancel <target> [--delete-session] [--cleanup-worktree] --json` | Terminate running worker process tree cleanly |
| `hermes-flock switch-model <target> -m <model> --json` | Hand off an idle worker to another model carrying context & worktree |
| `hermes-flock sessions <list\|read\|delete\|rename\|cleanup> --json` | Inspect or clean up flock/Hermes sessions |
| `hermes-flock worktree <diff\|remove> <target> --json` | Inspect `base_sha` diff or remove a worker git worktree |
| `hermes-flock ui [--demo] [--port 8765] [--no-open]` | Serve standalone local Web Dashboard over HTTP with ETag `304` polling |

## MCP Server Contract (`hermes-flock-mcp`, 12 Tools)

Run via `uvx --from "hermes-flock[mcp]" hermes-flock-mcp` or `python -m hermes_flock.mcp_server [--fallback]`.

| MCP Tool | Read-Only | Behavior |
| --- | :---: | --- |
| `discover_hermes_catalog` | Yes | Discover local Hermes profiles, aliases, providers, context lengths & vision flags |
| `list_roles` | Yes | Return dynamic cognitive role routing matrix across model families |
| `get_flock_status` | Yes | Inspect live workers, swarms, token usage, responses & `#seq` boards |
| `run_council` | No | Cross-family proposals, blind anonymization & Red-Team Judge synthesis |
| `run_code_race` | No | Isolated git-worktree Best-of-N coding, `verify_cmd`, diffs & blind judging |
| `merge_race_winner` | No | Merge or cherry-pick a winning race worktree branch cleanly |
| `run_build_verify` | No | Scout → Builder → checks → guaranteed different-family Reviewer → `--resume` fix loop |
| `run_flock_loop` | No | Autonomous peer-to-peer `@mention` swarm loop with standby specialists |
| `spawn_worker` | No | Spawn a single JIT worker session with optional role routing & worktree |
| `send_to_worker` | No | Resume an existing worker session via `--resume` |
| `cancel_worker` | No | Terminate a running worker process tree safely |
| `cleanup_sessions` | No | Delete finished flock-tracked sessions & optional git worktrees |

## Development & Verification Commands

```bash
python -m pip install -e ".[dev,mcp]"
ruff check src tests
python -m pytest -v
python -m build
python -m twine check dist/*
```

## Critical Invariants

1. **Zero `stdout` pollution in MCP mode:** `mcp_server.py` communicates over `stdio` JSON-RPC 2.0; never print debug output to `stdout`.
2. **Windows silent execution:** All child processes on `win32` pass `CREATE_NO_WINDOW` (`0x08000000`) + hidden `STARTUPINFO` via `config.hidden_subprocess_kwargs()`.
3. **Zero credential leakage:** `catalog.strip_secrets()` recursively redacts sensitive keys (`key`, `secret`, `token`, `password`, `auth`, `cookie`, `credential`) before returning any catalog data.
4. **Exact MCP Registry naming & Skill parity:** Keep `io.github.UxmanX/hermes-flock` casing intact in `server.json` (`len(description) <= 100`) and `README.md` (`<!-- mcp-name: io.github.UxmanX/hermes-flock -->`), and keep `SKILL.md` byte-identical to `skills/hermes-flock/SKILL.md`.
