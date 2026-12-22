# MCP Setup Guide for `hermes-flock`

`hermes-flock` ships a native 12-tool Model Context Protocol (MCP) server (`hermes-flock-mcp`) over **stdio**. It automatically uses the official MCP Python SDK (`mcp.server.fastmcp.FastMCP` on `mcp` 1.x or `mcp.server.mcpserver.MCPServer` on `mcp` 2.x) when the `mcp` extra is installed (`hermes-flock[mcp]`) and falls back to a built-in zero-dependency pure-Python stdlib JSON-RPC 2.0 stdio transport when running with minimal dependencies.

---

## Prerequisites

- **Recommended (zero local venv required):** [`uv`](https://docs.astral.sh/uv/) (`uvx`) with Python 3.10+
- **Alternative (local install):**
  ```bash
  pip install "hermes-flock[mcp]"
  # or minimal core install (uses built-in JSON-RPC 2.0 stdio fallback):
  pip install hermes-flock
  ```
- **Optional environment variables:**
  - `HERMES_HOME`: Override Hermes Agent home directory (auto-discovered across Windows, macOS, and Linux when unset).
  - `HERMES_FLOCK_MOCK`: Set to `1` to run all 12 tools deterministically with zero API keys (including real git-worktree races).

---

## Client Configuration Snippets

### 1. Claude Code

**One-command CLI setup:**
```bash
claude mcp add hermes-flock -- uvx --from "hermes-flock[mcp]" hermes-flock-mcp
```

**Or install as a full Claude Code Plugin (bundles both `skills/hermes-flock` and `hermes-flock-mcp`):**
```bash
/plugin marketplace add UxmanX/hermes-flock
/plugin install hermes-flock@uxmanx-hermes-flock
```

**Or project-scoped `.mcp.json`:**
```json
{
  "mcpServers": {
    "hermes-flock": {
      "command": "uvx",
      "args": ["--from", "hermes-flock[mcp]", "hermes-flock-mcp"]
    }
  }
}
```

---

### 2. Claude Desktop

Add to your `claude_desktop_config.json`:
- **macOS:** `~/Library/Application Support/Claude/claude_desktop_config.json`
- **Windows:** `%APPDATA%\Claude\claude_desktop_config.json`

```json
{
  "mcpServers": {
    "hermes-flock": {
      "command": "uvx",
      "args": ["--from", "hermes-flock[mcp]", "hermes-flock-mcp"],
      "env": {
        "HERMES_FLOCK_MOCK": "0"
      }
    }
  }
}
```

---

### 3. Cursor

Add to `.cursor/mcp.json` (project) or `~/.cursor/mcp.json` (global):

```json
{
  "mcpServers": {
    "hermes-flock": {
      "command": "uvx",
      "args": ["--from", "hermes-flock[mcp]", "hermes-flock-mcp"]
    }
  }
}
```

---

### 4. VS Code (GitHub Copilot MCP)

Add to `.vscode/mcp.json` in your workspace (or user MCP settings):

```json
{
  "servers": {
    "hermes-flock": {
      "type": "stdio",
      "command": "uvx",
      "args": ["--from", "hermes-flock[mcp]", "hermes-flock-mcp"]
    }
  }
}
```

---

### 5. Windsurf

Add to `~/.codeium/windsurf/mcp_config.json`:

```json
{
  "mcpServers": {
    "hermes-flock": {
      "command": "uvx",
      "args": ["--from", "hermes-flock[mcp]", "hermes-flock-mcp"]
    }
  }
}
```

---

### 6. Antigravity

Add to your Antigravity `mcp_config.json`:

```json
{
  "mcpServers": {
    "hermes-flock": {
      "command": "uvx",
      "args": ["--from", "hermes-flock[mcp]", "hermes-flock-mcp"]
    }
  }
}
```

*(Optional)* For the embedded Antigravity Sidecar board pane, copy `plugins/antigravity-sidecar/` to `~/.gemini/config/plugins/hermes-flock`.

---

### 7. Hermes Agent

Add to `~/.hermes/config.yaml`:

```yaml
mcp_servers:
  hermes-flock:
    command: "uvx"
    args:
      - "--from"
      - "hermes-flock[mcp]"
      - "hermes-flock-mcp"
```

Or register via the Hermes CLI:

```bash
hermes mcp add hermes-flock \
  --command "uvx" \
  --args "--from" "hermes-flock[mcp]" "hermes-flock-mcp"
```

---

## Using a Local Python Environment Instead of `uvx`

If you installed `hermes-flock` into a local virtual environment, point directly to the console script:

```json
{
  "mcpServers": {
    "hermes-flock": {
      "command": "hermes-flock-mcp",
      "args": []
    }
  }
}
```

Or invoke via Python module:

```json
{
  "mcpServers": {
    "hermes-flock": {
      "command": "python",
      "args": ["-m", "hermes_flock.mcp_server"]
    }
  }
}
```

---

## Exposed MCP Tools (12 Total)

Every tool returns structured JSON suitable for direct agent consumption and supports `mock=true` for zero-API dry runs:

| Tool | Purpose |
| --- | --- |
| `discover_hermes_catalog` | Reads local Hermes profiles, configured providers, model aliases, delegation routes, context lengths, and vision flags with all secrets redacted. |
| `list_roles` | Resolves the dynamic cognitive role matrix (`architect`, `builder`, `planner`, `reasoner`, `verifier`, `redteam`, `scout`, `fast`, `utility`) across discovered model families. |
| `run_council` | Runs parallel cross-family proposals, strips model/brand tokens into shuffled `Proposal A/B/C`, and returns an independent Red-Team Judge synthesis plus post-judge `model_map`. |
| `run_code_race` | Runs Best-of-N coding in isolated git worktrees with dependency hydration, deterministic `verify_cmd`, `base_sha` unified diffs, and blind cross-family judging. |
| `merge_race_winner` | Integrates a winning race candidate's worktree branch into its base repository via `merge` or `cherry-pick` with conflict reporting. |
| `run_build_verify` | Runs optional Scout → Builder → deterministic `verify_cmd` → guaranteed different-family Adversarial Reviewer → automated `--resume` fix loop. |
| `run_flock_loop` | Runs an autonomous peer-to-peer `@mention` swarm loop across named workers with on-demand `standby` specialists and `[done]` termination. |
| `spawn_worker` | Starts a single JIT Hermes worker session routed by cognitive role or model/profile, with optional git worktree isolation. |
| `send_to_worker` | Sends a follow-up turn to an existing worker session via Hermes `--resume` while preserving full conversation history. |
| `get_flock_status` | Reads live worker/swarm state, token counts, streaming activity, responses, and shared `#seq` message boards. |
| `cancel_worker` | Terminates a running worker process tree safely and optionally removes its session and worktree. |
| `cleanup_sessions` | Deletes finished flock-tracked sessions and optionally removes associated git worktrees without touching personal Hermes sessions. |

---

## Troubleshooting

- **Strict stdio framing:** `hermes-flock-mcp` never writes diagnostic logs to `stdout`; all JSON-RPC 2.0 frames travel cleanly over `stdout`, with errors routed to `stderr`.
- **Smoke test locally (stdlib JSON-RPC 2.0 fallback):**
  ```bash
  echo '{"jsonrpc":"2.0","id":1,"method":"tools/list"}' | hermes-flock-mcp --fallback
  ```
- **Test a mock council call over stdio:**
  ```bash
  echo '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"run_council","arguments":{"question":"Postgres vs SQLite for single-node cache?","preset":"fast","mock":true}}}' | hermes-flock-mcp --fallback
  ```
