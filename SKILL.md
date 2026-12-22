---
name: hermes-flock
description: "Zero-daemon JIT multi-agent orchestrator for Hermes Agent: cross-family blind architecture councils, isolated git-worktree coding races with deterministic test verification, guaranteed different-family build-verify fix loops, peer-to-peer @mention flocks with standby specialists, live Web UI, and 12-tool MCP server. Use whenever coordinating multiple LLM families, racing code implementations in git worktrees, running adversarial cross-family code reviews, or managing Hermes worker sessions."
license: MIT
compatibility: "Python 3.10+. Works cross-platform (Windows, macOS, Linux) via CLI (hermes-flock / hflock), Python API, or MCP server (hermes-flock-mcp). Supports zero-API deterministic --mock mode without Hermes installed."
metadata:
  author: UxmanX
  version: "0.1.0"
  repository: "https://github.com/UxmanX/hermes-flock"
---

# `hermes-flock` — Zero-Daemon JIT Multi-Agent Orchestration for Hermes Agent

Orchestrate multiple model families (`Anthropic`, `OpenAI`, `Google`, `DeepSeek`, `xAI`, `Meta`, `Mistral`, `Qwen`, `Local`) on demand without running a background daemon. Every topology supports both live Hermes Agent execution and zero-API deterministic `--mock` mode (`HERMES_FLOCK_MOCK=1`).

## Quick Install

```bash
# Install this Agent Skill (Claude Code, Cursor, Codex, Windsurf, Antigravity, Copilot)
npx skills add UxmanX/hermes-flock

# Install Python package + CLI
pip install hermes-flock

# Or run the 12-tool MCP server directly with uvx (no local venv needed)
uvx --from "hermes-flock[mcp]" hermes-flock-mcp
```

---

## Topology Decision Guide

| Goal | Use This Topology | CLI | MCP Tool |
| --- | --- | --- | --- |
| Architecture, tradeoff, or design decision | **Blind Cross-Family Council** | `hermes-flock council "..." --json` | `run_council` |
| Competitive Best-of-N coding + automated tests | **Isolated Git-Worktree Race** | `hermes-flock race "..." --repo . --verify-cmd "pytest -q" --json` | `run_code_race` |
| Land winning race branch into base repo | **Clean Worktree Merge** | `hermes-flock merge <target> --cleanup --json` | `merge_race_winner` |
| Single implementation + guaranteed cross-family code review + fix loop | **Build-Verify** | `hermes-flock build-verify "..." --verify-cmd "pytest -q" --json` | `run_build_verify` |
| Collaborative multi-specialist handoffs (`@mention` + `standby`) | **Flock-Loop** | `hermes-flock flock-loop --title ... --goal ... --workers-file ... --json` | `run_flock_loop` |
| Single JIT worker or `--resume` follow-up | **Direct Worker Control** | `hermes-flock spawn` / `hermes-flock send` | `spawn_worker` / `send_to_worker` |

---

## Workflow A: Discover Catalog & Cognitive Roles

1. **Discover Sanitized Hermes Profiles & Models**:
   - MCP: `discover_hermes_catalog()` (or `discover_hermes_catalog(mock=True)`)
   - CLI: `hermes-flock discover --json`
   - Reads local Hermes `default` + `profiles/*` configurations read-only with all API keys, tokens, and credentials automatically redacted.
2. **Inspect Dynamic Role Routing Matrix**:
   - MCP: `list_roles()` (or `list_roles(mock=True)`)
   - CLI: `hermes-flock roles --json`
   - Maps `architect`, `builder`, `planner`, `reasoner`, `verifier`, `redteam`, `scout`, `fast`, and `utility` across discovered model families plus any overrides in `flock.toml`.
3. **Initialize Project Config**:
   - CLI: `hermes-flock init` (writes a commented `flock.toml` tailored to discovered models).

---

## Workflow B: Blind Cross-Family Council

Use for high-stakes architecture, schema, or technology decisions where single-model bias hurts quality:

- MCP: `run_council(question="...", preset="balanced")`
- CLI: `hermes-flock council "Compare event sourcing vs CDC outbox" --preset balanced --json`
- Proposers from distinct model families answer independently (text-only by default, `allow_tools=False`). Brand/model names are stripped and proposals are shuffled into `Proposal A/B/C` before an independent Red-Team Judge returns `winner`, `ranking`, `consensus`, `disagreements`, `risks`, `synthesized_plan`, and post-judge `model_map`.

---

## Workflow C: Isolated Git-Worktree Code Race + Merge

Use when you want 2–3 model families to implement the same feature independently, verify each patch deterministically, and judge real unified diffs:

1. **Run the Race**:
   - MCP: `run_code_race(prompt="...", repo_dir=".", verify_cmd="pytest -q", symlink_deps=[".venv"])`
   - CLI: `hermes-flock race "Implement async rate limiter" --repo . --verify-cmd "pytest -q" --symlink-deps ".venv" --json`
   - Each racer edits inside an isolated `git worktree` branch, runs `verify_cmd`, captures `base_sha` unified diffs + untracked file summaries, and gets scored blindly by a cross-family judge.
2. **Merge the Winner**:
   - MCP: `merge_race_winner(target="<worker_id_or_swarm_id>", cleanup_after=True)`
   - CLI: `hermes-flock merge <worker_id_or_swarm_id> --cleanup --json`

---

## Workflow D: Cross-Family Build-Verify Fix Loop

Use for structured delivery where the builder is audited by a guaranteed different model family:

- MCP: `run_build_verify(task="...", cwd=".", scout=True, worktree=True, verify_cmd="pytest -q", max_fix_rounds=2)`
- CLI: `hermes-flock build-verify "Add retry jitter and tests" --scout --worktree --verify-cmd "pytest -q" --max-fix-rounds 2 --json`
- Runs optional read-only Scout → Builder → deterministic `verify_cmd` → different-family Adversarial Reviewer (`BLOCKER`/`MAJOR`/`MINOR`, `VERDICT: PASS|FAIL`) → automated `--resume` fix turns until `PASS` or `max_fix_rounds`.

---

## Workflow E: Peer-to-Peer `@mention` Flock Loop & Live Web UI

- MCP: `run_flock_loop(title="...", goal="...", workers=[...], max_rounds=6)`
- CLI: `hermes-flock flock-loop --title "..." --goal "..." --workers-file examples/workers_demo.json --json`
- Supports `standby: true` specialists woken only when `@mentioned`, `--resume` turn continuity, `[done]` completion protocol, and live `#seq` board telemetry.
- **Inspect Live or Demo Runs in Browser**: `hermes-flock ui --demo` or `hermes-flock ui --port 8765`.

---

## 12 MCP Tools Reference (`hermes-flock-mcp`)

| Tool | Key Arguments | Returns (JSON) |
| --- | --- | --- |
| `discover_hermes_catalog` | `profile`, `include_cached`, `search`, `limit`, `mock` | Active profile, sanitized profiles, model aliases, providers, context lengths & vision flags |
| `list_roles` | `mock` | 9 cognitive roles mapped across inferred model families and `flock.toml` overrides |
| `run_council` | `question`, `preset`, `models`, `judge`, `allow_tools`, `ephemeral`, `mock` | Winner, ranking, consensus, disagreements, risks, `synthesized_plan` & post-judge `model_map` |
| `run_code_race` | `prompt`, `repo_dir`, `preset`, `racers`, `verify_cmd`, `symlink_deps`, `auto_merge`, `mock` | Winner label/branch, candidate diffs, test verification results, judge verdict & `merge_command` |
| `merge_race_winner` | `target`, `strategy`, `commit_message`, `cleanup_after`, `mock` | Merge status, `strategy`, `merged_sha`, and any conflict files |
| `run_build_verify` | `task`, `cwd`, `builder`, `verifier`, `scout`, `worktree`, `verify_cmd`, `max_fix_rounds`, `mock` | `verdict` (`PASS`/`FAIL`), `cross_family`, categorized findings (`BLOCKER`/`MAJOR`/`MINOR`) & rounds |
| `run_flock_loop` | `title`, `goal`, `workers`, `default_cwd`, `max_rounds`, `max_wall_seconds`, `mock` | `stop_reason`, `rounds_executed`, worker states, activated standbys & `#seq` board |
| `spawn_worker` | `prompt`, `name`, `role`, `model`, `profile`, `worktree`, `wait`, `ephemeral`, `mock` | Worker metadata, `session_id`, worktree details, status & `last_response` |
| `send_to_worker` | `target`, `prompt`, `profile`, `wait`, `timeout_seconds`, `mock` | Updated worker status, `turn_count`, tokens & `last_response` via `--resume` |
| `get_flock_status` | `worker_id`, `swarm_id`, `include_events`, `include_response`, `include_board`, `mock` | Live worker/swarm state, status counts, active events & `#seq` board |
| `cancel_worker` | `target`, `delete_session`, `cleanup_worktree`, `delete_branch`, `mock` | Updated worker status, `subprocess_terminated` & optional cleanup report |
| `cleanup_sessions` | `target`, `session_ids`, `swarm_id`, `cleanup_bridge`, `cleanup_worktree`, `delete_branch`, `mock` | `deleted_count`, deleted entries, `skipped_running` & any errors |

---

## CLI Quick Reference (All Commands Support `--json` and `--mock`)

```bash
hermes-flock init
hermes-flock discover --json
hermes-flock roles --json
hermes-flock council "Evaluate storage engine options" --preset balanced --mock --json
hermes-flock race "Add token bucket limiter" --repo . --verify-cmd "pytest -q" --mock --json
hermes-flock merge <worker_id> --cleanup --json
hermes-flock build-verify "Add input validation" --scout --verify-cmd "pytest -q" --mock --json
hermes-flock flock-loop --title "Audit" --goal "Review auth" --workers-file examples/workers_demo.json --mock --json
hermes-flock flock --title "Batch" --tasks-file tasks.json --synthesize --mock --json
hermes-flock spawn "Summarize repo layout" --role scout --wait --mock --json
hermes-flock send <worker_id> "List test gaps" --wait --mock --json
hermes-flock status --json
hermes-flock wait --swarm <swarm_id> --mode all --json
hermes-flock cancel <worker_id> --cleanup-worktree --json
hermes-flock sessions list --bridge-only --json
hermes-flock sessions cleanup --json
hermes-flock worktree diff <worker_id> --json
hermes-flock ui --demo
```
