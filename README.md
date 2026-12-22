# `hermes-flock`

<!-- mcp-name: io.github.UxmanX/hermes-flock -->

[![PyPI](https://img.shields.io/pypi/v/hermes-flock.svg)](https://pypi.org/project/hermes-flock/)
[![CI](https://github.com/UxmanX/hermes-flock/actions/workflows/ci.yml/badge.svg)](https://github.com/UxmanX/hermes-flock/actions/workflows/ci.yml)
[![Python 3.10–3.13](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![MCP Ready](https://img.shields.io/badge/MCP-12%20tools%20(stdio)-purple.svg)](docs/mcp-setup.md)
[![Glama MCP Server](https://glama.ai/mcp/servers/UxmanX/hermes-flock/badges/score.svg)](https://glama.ai/mcp/servers/UxmanX/hermes-flock)
[![Agent Skills](https://img.shields.io/badge/Agent%20Skills-SKILL.md-orange.svg)](SKILL.md)

**Zero-daemon JIT multi-agent orchestrator for Hermes Agent: cross-family blind councils, isolated git-worktree coding races, build-verify loops, `@mention` peer swarms, live Web UI, and 12-tool MCP server.**

<p align="center">
  <img src="https://raw.githubusercontent.com/UxmanX/hermes-flock/main/docs/assets/hermes_flock_demo.gif" alt="hermes-flock animated demo showing 3 model families racing in isolated git worktrees, deterministic pytest verification, blind cross-family judge verdict, and one-command merge" width="100%" />
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/UxmanX/hermes-flock/main/docs/assets/flock_board_showcase.png" alt="hermes-flock live web dashboard showing an isolated git-worktree multi-family code race, #seq coordination board, and worker family telemetry" width="100%" />
</p>

<details>
<summary><strong>View 4-topology architecture overview diagram</strong></summary>
<p align="center">
  <img src="https://raw.githubusercontent.com/UxmanX/hermes-flock/main/docs/assets/topologies_overview.png" alt="hermes-flock four core zero-daemon JIT orchestration topologies: Blind Council, Worktree Race, Build-Verify, and @mention Flock-Loop" width="100%" />
</p>
</details>

---

## Core Differentiators

1. **Zero-Daemon, Cross-Platform JIT Execution (Windows / macOS / Linux)**
   No background server, Redis broker, or Docker cluster to babysit. `hermes-flock` spawns Hermes Agent workers on demand via `hermes chat --query-file - --oneshot --format stream-json`, coordinates state with cross-platform file locks (`msvcrt` / `fcntl`), enforces silent subprocesses on Windows (`CREATE_NO_WINDOW`), and leaves zero idle footprint when a run finishes.
2. **Dynamic Provider-Agnostic Cross-Family Routing**
   Automatically discovers your existing Hermes profiles (`default` + `profiles/*`), redacts all API keys/tokens, infers model families (`anthropic`, `openai`, `google`, `deepseek`, `xai`, `meta`, `mistral`, `qwen`, `local`), maps 9 cognitive roles (`architect`, `builder`, `planner`, `reasoner`, `verifier`, `redteam`, `scout`, `fast`, `utility`), and guarantees a **different model family** reviews or judges another family's work whenever 2+ families exist.
3. **Isolated Git-Worktree Coding Races + Dependency Hydration**
   Let multiple model families race on real code inside separate `git worktree` branches, symlink heavy dependencies (`.venv`, `node_modules`) and copy `.env` cleanly, run your deterministic `--verify-cmd` (e.g. `pytest -q`) in every worktree, capture unified diffs from `base_sha`, let a blind cross-family judge crown the winner, and land the winning branch cleanly with `hermes-flock merge <worker>`.
4. **Zero-API Deterministic Mock Mode + Live Web Dashboard + 12 MCP Tools**
   Try every topology immediately—even with real git worktrees—using `--mock` (`HERMES_FLOCK_MOCK=1`), inspect runs live with `hermes-flock ui --demo`, or connect the 12-tool TDQS Grade-A MCP server (`hermes-flock-mcp`) to Claude Code, Cursor, VS Code, Windsurf, Antigravity, or Hermes Agent.

---

## Why `hermes-flock`?

| Capability | `hermes-flock` | Single-Model Hermes | CrewAI / AutoGen | LangGraph |
| --- | :---: | :---: | :---: | :---: |
| **Zero-Daemon JIT Execution (No Always-On Server)** | Yes | Yes | Runtime daemon | Graph runtime |
| **Blind Anonymized Cross-Family Architecture Council** | Yes | No | Custom | Custom |
| **Isolated Git-Worktree Best-of-N Code Race + `verify_cmd`** | Yes | No | No | No |
| **Guaranteed Different-Family Adversarial `build-verify` + `--resume` Fix Loop** | Yes | No | Manual | Manual |
| **Peer-to-Peer `@mention` Flock Loop w/ On-Demand Standby Specialists** | Yes | No | Partial | Custom |
| **Zero-Dep Standalone Live Web UI (`hermes-flock ui`) + Antigravity Sidecar** | Yes | No | Paid / Separate | LangSmith |
| **Deterministic Zero-API `--mock` Mode (Real Git Worktrees in CI)** | Yes | No | No | No |
| **12-Tool MCP Server (`FastMCP` + Zero-Dep Stdlib Fallback) + `SKILL.md`** | Yes | N/A | No | Separate |

---

## Architecture Pipeline

```mermaid
flowchart LR
    CLI["CLI (hermes-flock / hflock)\nMCP Server (12 tools)\nPython API"] --> CAT["Catalog & Role Router\n(Hermes Profiles, Redaction,\nFamily Inference, flock.toml)"]
    CAT --> TOP["5 JIT Orchestration Topologies\nCouncil | Worktree Race | Build-Verify\nFlock-Loop | Parallel Flock"]
    TOP --> WT["Git Worktree Manager\n(base_sha Diffs, Symlink Hydration,\nClean Merge / Cherry-Pick)"]
    TOP --> RUN["FlockRunner\n(Hermes stream-json / --resume\nor Zero-API MockBackend)"]
    RUN --> STORE["Atomic Store & Live Telemetry\n(msvcrt/fcntl Locks, flock_state.json,\nflock_live.json, RO state.db)"]
    STORE --> UI["Zero-Dep Live Web UI\n(ETag 304, #seq Board,\nAntigravity Sidecar)"]
```

---

## One-Line Installs

### Python Package & CLI
```bash
pip install hermes-flock
```

Optional MCP SDK extra (note: `hermes-flock-mcp` also ships a zero-dependency pure-Python stdlib JSON-RPC 2.0 fallback):
```bash
pip install "hermes-flock[mcp]"
```

### MCP Server (Claude Code, Claude Desktop, Cursor, VS Code, Windsurf, Antigravity, Hermes)
```bash
# Zero-install execution via uvx
uvx --from "hermes-flock[mcp]" hermes-flock-mcp

# Claude Code one-liner
claude mcp add hermes-flock -- uvx --from "hermes-flock[mcp]" hermes-flock-mcp
```
See **[`docs/mcp-setup.md`](docs/mcp-setup.md)** for copy-paste JSON/YAML configs for all 7 MCP clients.

### Agent Skill & Claude Code Plugin
```bash
# Open Agent Skills standard (Claude Code, Cursor, Codex, Windsurf, Antigravity, Copilot)
npx skills add UxmanX/hermes-flock
```
Or install as a full Claude Code plugin (bundles both `skills/hermes-flock` and `hermes-flock-mcp`):
```bash
/plugin marketplace add UxmanX/hermes-flock
/plugin install hermes-flock@uxmanx-hermes-flock
```

### Antigravity Native Sidecar Plugin
Copy `plugins/antigravity-sidecar/` into your Antigravity plugins directory (`~/.gemini/config/plugins/hermes-flock`) for an embedded live sidecar board alongside the standalone browser UI.

---

## Quickstart Workflows

Try any workflow immediately with zero API keys by appending `--mock` (remove `--mock` once Hermes Agent is configured):

### 1. Discover Catalog, Roles & Starter Config
```bash
hermes-flock init                                    # Generate starter flock.toml
hermes-flock discover --json                         # Inspect Hermes profiles & models (secrets redacted)
hermes-flock roles --json                            # View auto-mapped cognitive role matrix
```

### 2. Cross-Family Blind Architecture Council
```bash
hermes-flock council \
  "Should our multi-tenant queue use Postgres SKIP LOCKED or NATS JetStream?" \
  --preset balanced --mock --json
```
Proposers from distinct model families answer independently, brand/model tokens are stripped and shuffled into `Proposal A/B/C`, and an independent Red-Team Judge returns consensus, disagreements, risks, and a synthesized plan before revealing `model_map`.

### 3. Isolated Git-Worktree Competitive Code Race
```bash
hermes-flock race \
  "Implement an async token-bucket rate limiter with cancellation safety" \
  --repo . \
  --preset balanced \
  --verify-cmd "pytest -q" \
  --symlink-deps ".venv" \
  --mock --json

# Land the winning candidate cleanly onto your branch:
hermes-flock merge <winner_worker_id> --cleanup --json
```

### 4. Cross-Family Build-Verify Fix Loop
```bash
hermes-flock build-verify \
  "Refactor retry middleware with jittered exponential backoff and add unit tests" \
  --scout --worktree --verify-cmd "pytest -q" --max-fix-rounds 2 --mock --json
```

### 5. Peer-to-Peer `@mention` Autonomous Flock Loop
```bash
hermes-flock flock-loop \
  --title "API Resilience Upgrade" \
  --goal "Design, implement, and red-team circuit breakers across HTTP clients" \
  --workers-file examples/workers_demo.json \
  --max-rounds 6 --mock --json
```

### 6. Standalone Live Web Dashboard
```bash
# Instant multi-family interactive demo preview (zero API keys needed)
hermes-flock ui --demo

# Live telemetry monitor reading flock_live.json on port 8765
hermes-flock ui --port 8765
```

---

## Python API Example

```python
from hermes_flock import (
    FlockRunner,
    list_roles,
    merge_race_winner,
    run_build_verify,
    run_code_race,
    run_council,
    run_flock_loop,
)

# 1. Inspect cognitive roles across discovered families (or mock=True for zero-API tests)
roles = list_roles(mock=True)

# 2. Run a blind cross-family architecture council
council = run_council(
    "Design a zero-downtime schema migration strategy for multi-region Postgres.",
    preset="balanced",
    backend="mock",
)
print(council["winner"], council["winner_model"], council["winner_family"])

# 3. Race models in isolated git worktrees with deterministic pytest verification
race = run_code_race(
    "Add deterministic circuit-breaker helper with unit tests.",
    repo_dir=".",
    verify_cmd="pytest -q",
    backend="mock",
)
print(race["winner_label"], race["merge_command"])

# 4. Merge the winning branch cleanly
merged = merge_race_winner(race["swarm_id"], cleanup_after=True, backend="mock")
print("Merged:", merged["merged"], merged["merged_sha"])

# 5. Run cross-family build-verify with automated --resume fix rounds
bv = run_build_verify(
    "Add input validation and type annotations to config loader.",
    verify_cmd="pytest -q",
    max_fix_rounds=2,
    backend="mock",
)
print("Verdict:", bv["verdict"], "Cross-family:", bv["cross_family"])
```

---

## 12 MCP Tools (`hermes-flock-mcp`)

| Category | Tool | Description |
| --- | --- | --- |
| **Discovery (RO)** | `discover_hermes_catalog` | Read local Hermes profiles, providers, model aliases, context lengths & vision flags (secrets redacted). |
| **Discovery (RO)** | `list_roles` | Resolve the dynamic cognitive role routing matrix across discovered model families and `flock.toml` overrides. |
| **Discovery (RO)** | `get_flock_status` | Read live status, token counts, streaming activity, responses, and `#seq` boards for workers and swarms. |
| **Ensembles** | `run_council` | Parallel cross-family proposals, blind anonymization (`Proposal A/B/C`), and independent Red-Team Judge synthesis. |
| **Ensembles** | `run_code_race` | Best-of-N coding in isolated git worktrees with `verify_cmd`, `base_sha` unified diffs, and blind judging. |
| **Ensembles** | `merge_race_winner` | Merge or cherry-pick a winning race worktree branch into its base repository with conflict detection. |
| **Ensembles** | `run_build_verify` | Optional Scout → Builder → deterministic `verify_cmd` → guaranteed different-family Reviewer → `--resume` fix loop. |
| **Ensembles** | `run_flock_loop` | Autonomous peer-to-peer `@mention` swarm loop with standby specialists, `--resume` continuity, and `[done]` protocol. |
| **Workers** | `spawn_worker` | Spawn a single JIT Hermes worker session routed by cognitive role or model, with optional git worktree isolation. |
| **Workers** | `send_to_worker` | Send a follow-up prompt to an existing worker via Hermes `--resume` without losing conversation context. |
| **Lifecycle** | `cancel_worker` | Terminate a running worker process tree cleanly (image-verified on Windows, process group on POSIX). |
| **Lifecycle** | `cleanup_sessions` | Delete finished flock-tracked sessions and optionally remove associated git worktrees without touching personal sessions. |

---

## Try & Inspect on Glama

`hermes-flock` is listed on the **[Glama MCP Server Directory (`UxmanX/hermes-flock`)](https://glama.ai/mcp/servers/UxmanX/hermes-flock)** with a root `Dockerfile` for containerized inspection. Before installing locally, you can:

- Browse all 12 MCP tools, parameter schemas, and live quality scores on the **[Glama server page](https://glama.ai/mcp/servers/UxmanX/hermes-flock)**
- Test every tool interactively (including zero-API `mock=true` mode!) using **[Glama MCP Inspector](https://glama.ai/mcp/inspector)**

[![Glama MCP Server](https://glama.ai/mcp/servers/UxmanX/hermes-flock/badges/score.svg)](https://glama.ai/mcp/servers/UxmanX/hermes-flock)

---

## License

MIT License — Copyright (c) 2026 Usman Saleem. See [LICENSE](LICENSE) for details.
