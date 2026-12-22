"""Model Context Protocol (MCP) server for ``hermes-flock``.

Exposes 12 focused multi-agent orchestration tools returning structured JSON:
  1.  discover_hermes_catalog
  2.  list_roles
  3.  run_council
  4.  run_code_race
  5.  merge_race_winner
  6.  run_build_verify
  7.  run_flock_loop
  8.  spawn_worker
  9.  send_to_worker
  10. get_flock_status
  11. cancel_worker
  12. cleanup_sessions

Runtime support:
  - Uses the official MCP Python SDK (``mcp.server.fastmcp.FastMCP`` on mcp 1.x or
    ``mcp.server.mcpserver.MCPServer`` on mcp 2.x) when ``mcp`` is installed.
  - Includes a zero-dependency pure-Python stdlib JSON-RPC 2.0 stdio fallback so
    ``hermes-flock-mcp`` runs cleanly even without optional extras installed.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from typing import Annotated, Any, Callable, Dict, List, Literal, Optional, TextIO, Tuple, Union

from pydantic import Field

from . import __version__
from .config import is_mock_env_enabled, load_config
from .ensemble import (
    merge_race_winner as _merge_race_winner,
)
from .ensemble import (
    run_build_verify as _run_build_verify,
)
from .ensemble import (
    run_code_race as _run_code_race,
)
from .ensemble import (
    run_council as _run_council,
)
from .ensemble import (
    run_flock_loop as _run_flock_loop,
)
from .roles import list_roles as _list_roles
from .runner import FlockRunner

SERVER_NAME = "hermes-flock"
PROTOCOL_VERSION = "2024-11-05"
SERVER_INSTRUCTIONS = (
    "Zero-daemon JIT multi-agent orchestrator for Hermes Agent exposing 12 tools across four disjoint areas: "
    "1) Discovery (read-only, local): discover_hermes_catalog (sanitized Hermes profiles and models), "
    "list_roles (dynamic cognitive role routing matrix), and get_flock_status (live workers, swarms, and boards). "
    "2) Multi-family ensembles: run_council (blind anonymized architecture/decision council), "
    "run_code_race (Best-of-N coding in isolated git worktrees with verification), merge_race_winner "
    "(merge/cherry-pick a race branch into its base repo), run_build_verify (Scout -> Builder -> "
    "cross-family adversarial Reviewer -> fix loop), and run_flock_loop (autonomous @mention peer swarm). "
    "3) Direct worker control: spawn_worker (new Hermes session) and send_to_worker (--resume follow-up). "
    "4) Lifecycle cleanup: cancel_worker (stop a running worker) and cleanup_sessions (delete finished sessions/worktrees). "
    "Set mock=True (or HERMES_FLOCK_MOCK=1) on any tool to execute deterministically without API keys."
)


def _make_runner(*, mock: bool = False, reconcile: bool = True) -> FlockRunner:
    cfg = load_config()
    eff_mock = bool(mock) or is_mock_env_enabled() or cfg.backend == "mock"
    return FlockRunner(
        config=cfg,
        backend="mock" if eff_mock else "hermes",
        reconcile=reconcile,
    )


def _mock_catalog_payload(
    *,
    profile: Optional[str] = None,
    search: Optional[str] = None,
    limit: int = 50,
) -> Dict[str, Any]:
    entries = [
        {
            "model_id": "claude-opus-4",
            "alias": "opus",
            "profile": "mock",
            "provider": "anthropic",
            "base_url": None,
            "context_length": 200_000,
            "supports_vision": True,
            "is_default": True,
            "source": "mock",
        },
        {
            "model_id": "gpt-5",
            "alias": "gpt5",
            "profile": "mock",
            "provider": "openai",
            "base_url": None,
            "context_length": 400_000,
            "supports_vision": True,
            "is_default": False,
            "source": "mock",
        },
        {
            "model_id": "deepseek-r1",
            "alias": "deepseek",
            "profile": "mock",
            "provider": "deepseek",
            "base_url": None,
            "context_length": 128_000,
            "supports_vision": False,
            "is_default": False,
            "source": "mock",
        },
        {
            "model_id": "gemini-2.5-pro",
            "alias": "gemini",
            "profile": "mock",
            "provider": "google",
            "base_url": None,
            "context_length": 1_000_000,
            "supports_vision": True,
            "is_default": False,
            "source": "mock",
        },
        {
            "model_id": "grok-3",
            "alias": "grok",
            "profile": "mock",
            "provider": "xai",
            "base_url": None,
            "context_length": 131_072,
            "supports_vision": False,
            "is_default": False,
            "source": "mock",
        },
    ]
    if search and search.strip():
        needle = search.strip().lower()
        entries = [
            e
            for e in entries
            if needle in e["model_id"].lower()
            or needle in e["alias"].lower()
            or needle in e["provider"].lower()
        ]
    entries = entries[: max(1, int(limit))]
    prof_name = profile if (profile and profile not in ("all", "auto")) else "mock"
    return {
        "active_profile": prof_name,
        "profile_count": 1,
        "mock": True,
        "profiles": [
            {
                "profile": prof_name,
                "is_active": True,
                "default_model": "claude-opus-4",
                "default_provider": "anthropic",
                "aliases": {e["alias"]: e["model_id"] for e in entries},
                "delegation_routes": [],
                "enabled_plugins": [],
            }
        ],
        "all_models": entries,
    }


# ── 12 Focused MCP Tool Handlers ─────────────────────────────────────────────


def discover_hermes_catalog(
    profile: Annotated[
        Optional[str],
        Field(description="Optional Hermes profile name filter (e.g. 'default', a named profile, or 'all')."),
    ] = None,
    include_cached: Annotated[
        bool,
        Field(description="Include cached remote provider model listings when present on disk."),
    ] = False,
    search: Annotated[
        Optional[str],
        Field(description="Optional case-insensitive substring filter applied to model IDs, aliases, and providers."),
    ] = None,
    limit: Annotated[
        int,
        Field(ge=1, le=500, description="Maximum number of models returned per profile."),
    ] = 50,
    mock: Annotated[
        bool,
        Field(description="Return a deterministic synthetic multi-family catalog without reading host Hermes configs."),
    ] = False,
) -> Dict[str, Any]:
    """Read local Hermes profiles, model aliases, providers, context lengths, and vision flags with secrets redacted."""
    runner = _make_runner(mock=mock, reconcile=False)
    if runner.is_mock:
        return _mock_catalog_payload(profile=profile, search=search, limit=limit)
    return runner.discover_catalog(
        profile=profile,
        include_cached=include_cached,
        search=search,
        limit=limit,
    )


def list_roles(
    mock: Annotated[
        bool,
        Field(description="Resolve the cognitive role matrix against the deterministic multi-family mock pool."),
    ] = False,
) -> Dict[str, Any]:
    """Return the dynamic cognitive role routing matrix mapped across discovered Hermes model families."""
    runner = _make_runner(mock=mock, reconcile=False)
    catalog = None if runner.is_mock else runner.discover_catalog()
    roles = _list_roles(catalog=catalog, config=runner.config, mock=runner.is_mock)
    return {
        "backend": runner.backend,
        "role_count": len(roles),
        "roles": roles,
    }


def run_council(
    question: Annotated[
        str,
        Field(description="Architecture, design, or strategy question evaluated independently by cross-family proposers."),
    ],
    preset: Annotated[
        Literal["fast", "balanced", "max"],
        Field(description="Panel size preset auto-selected across distinct model families ('fast', 'balanced', or 'max')."),
    ] = "balanced",
    models: Annotated[
        Optional[List[str]],
        Field(description="Optional explicit list of proposer model IDs, Hermes aliases, or cognitive roles."),
    ] = None,
    judge: Annotated[
        Optional[str],
        Field(description="Optional explicit Red-Team Judge model ID, alias, or role."),
    ] = None,
    cwd: Annotated[
        Optional[str],
        Field(description="Optional local working directory path for proposer context."),
    ] = None,
    allow_tools: Annotated[
        bool,
        Field(description="Enable coding/filesystem tools for proposers (default false runs advisory text-only proposals)."),
    ] = False,
    ephemeral: Annotated[
        bool,
        Field(description="Delete temporary Hermes worker sessions automatically once the council finishes."),
    ] = True,
    shuffle: Annotated[
        bool,
        Field(description="Randomly shuffle anonymized Proposal A/B/C ordering before judging to remove position bias."),
    ] = True,
    timeout_seconds: Annotated[
        float,
        Field(ge=1.0, le=3600.0, description="Per-stage wall-clock timeout in seconds."),
    ] = 300.0,
    mock: Annotated[
        bool,
        Field(description="Execute using the deterministic zero-API mock backend instead of live Hermes models."),
    ] = False,
) -> Dict[str, Any]:
    """Run parallel cross-family proposals, blind anonymization, and an independent Red-Team Judge synthesis."""
    runner = _make_runner(mock=mock, reconcile=False)
    return _run_council(
        question,
        runner=runner,
        preset=preset,
        models=models,
        judge=judge,
        cwd=cwd,
        allow_tools=allow_tools,
        ephemeral=ephemeral,
        shuffle=shuffle,
        timeout_seconds=timeout_seconds,
    )


def run_code_race(
    prompt: Annotated[
        str,
        Field(description="Implementation task executed competitively in isolated git worktrees."),
    ],
    repo_dir: Annotated[
        str,
        Field(description="Local path to the target git repository root."),
    ],
    preset: Annotated[
        Literal["fast", "balanced", "max"],
        Field(description="Racer count preset across model families ('fast'=2, 'balanced'=2, 'max'=3)."),
    ] = "balanced",
    racers: Annotated[
        Optional[List[str]],
        Field(description="Optional explicit list of racer model IDs, aliases, or cognitive roles."),
    ] = None,
    judge: Annotated[
        Optional[str],
        Field(description="Optional explicit cross-family judge model ID, alias, or role."),
    ] = None,
    verify_cmd: Annotated[
        Optional[str],
        Field(description="Optional deterministic shell command (e.g. 'pytest -q') executed inside each candidate worktree."),
    ] = None,
    symlink_deps: Annotated[
        Optional[List[str]],
        Field(description="Optional dependency folders to symlink from repo_dir into each worktree (e.g. ['.venv', 'node_modules'])."),
    ] = None,
    copy_files: Annotated[
        Optional[List[str]],
        Field(description="Optional untracked config files to copy into each worktree (e.g. ['.env'])."),
    ] = None,
    auto_merge: Annotated[
        bool,
        Field(description="Automatically merge the winning candidate branch into repo_dir after judging."),
    ] = False,
    merge_strategy: Annotated[
        Literal["merge", "cherry-pick"],
        Field(description="Git integration strategy used when auto_merge is true."),
    ] = "merge",
    cleanup_losers: Annotated[
        bool,
        Field(description="Remove non-winning git worktrees after the judge picks a winner."),
    ] = False,
    ephemeral: Annotated[
        bool,
        Field(description="Delete temporary Hermes chat sessions after collecting diffs while preserving git branches."),
    ] = True,
    timeout_seconds: Annotated[
        float,
        Field(ge=1.0, le=3600.0, description="Per-stage wall-clock timeout in seconds."),
    ] = 600.0,
    mock: Annotated[
        bool,
        Field(description="Execute deterministically using real git worktrees and the zero-API mock backend."),
    ] = False,
) -> Dict[str, Any]:
    """Run Best-of-N coding in isolated git worktrees with deterministic verification, unified diffs, and blind judging."""
    runner = _make_runner(mock=mock, reconcile=False)
    return _run_code_race(
        prompt,
        repo_dir=repo_dir,
        runner=runner,
        racers=racers,
        preset=preset,
        judge=judge,
        verify_cmd=verify_cmd,
        symlink_deps=symlink_deps,
        copy_files=copy_files,
        auto_merge=auto_merge,
        merge_strategy=merge_strategy,
        cleanup_losers=cleanup_losers,
        ephemeral=ephemeral,
        timeout_seconds=timeout_seconds,
    )


def merge_race_winner(
    target: Annotated[
        str,
        Field(description="Winning candidate worker_id, worker name, worktree branch name, or race swarm_id."),
    ],
    strategy: Annotated[
        Literal["merge", "cherry-pick"],
        Field(description="Git integration strategy into the base repository ('merge' or 'cherry-pick')."),
    ] = "merge",
    commit_message: Annotated[
        Optional[str],
        Field(description="Optional custom git commit message for the merge or auto-committed worktree changes."),
    ] = None,
    cleanup_after: Annotated[
        bool,
        Field(description="Remove the candidate git worktree directory after a clean merge."),
    ] = False,
    mock: Annotated[
        bool,
        Field(description="Resolve the target against the mock-enabled runner configuration."),
    ] = False,
) -> Dict[str, Any]:
    """Merge or cherry-pick a winning race candidate worktree branch into its base repository."""
    runner = _make_runner(mock=mock, reconcile=False)
    return _merge_race_winner(
        target,
        runner=runner,
        strategy=strategy,
        commit_message=commit_message,
        cleanup_after=cleanup_after,
    )


def run_build_verify(
    task: Annotated[
        str,
        Field(description="Coding or refactoring task executed by the builder and audited by a cross-family reviewer."),
    ],
    cwd: Annotated[
        Optional[str],
        Field(description="Local workspace or git repository directory path."),
    ] = None,
    builder: Annotated[
        str,
        Field(description="Builder role name or Hermes model alias (default: 'builder')."),
    ] = "builder",
    verifier: Annotated[
        Optional[str],
        Field(description="Optional explicit reviewer model alias or role; auto-picks a different family when omitted."),
    ] = None,
    scout: Annotated[
        bool,
        Field(description="Run a fast read-only repository scout stage before building."),
    ] = False,
    fast_verify: Annotated[
        bool,
        Field(description="Prefer a fast cross-family verifier over heavier reasoning models."),
    ] = False,
    enforce_cross_family: Annotated[
        bool,
        Field(description="Guarantee the adversarial reviewer comes from a different model family than the builder when >=2 families exist."),
    ] = True,
    worktree: Annotated[
        bool,
        Field(description="Isolate builder edits inside a dedicated git worktree instead of editing cwd directly."),
    ] = False,
    verify_cmd: Annotated[
        Optional[str],
        Field(description="Optional deterministic test or lint shell command run after each build/fix round."),
    ] = None,
    max_fix_rounds: Annotated[
        int,
        Field(ge=0, le=10, description="Maximum automated --resume fix iterations after a reviewer FAIL verdict."),
    ] = 1,
    ephemeral: Annotated[
        bool,
        Field(description="Delete temporary Hermes sessions once the build-verify loop finishes."),
    ] = True,
    timeout_seconds: Annotated[
        float,
        Field(ge=1.0, le=3600.0, description="Per-stage wall-clock timeout in seconds."),
    ] = 600.0,
    mock: Annotated[
        bool,
        Field(description="Execute deterministically using the zero-API mock backend."),
    ] = False,
) -> Dict[str, Any]:
    """Run Scout (optional) -> Builder -> deterministic checks -> Cross-Family Adversarial Reviewer -> --resume fix loop."""
    runner = _make_runner(mock=mock, reconcile=False)
    return _run_build_verify(
        task,
        runner=runner,
        cwd=cwd,
        builder=builder,
        verifier=verifier,
        scout=scout,
        fast_verify=fast_verify,
        enforce_cross_family=enforce_cross_family,
        worktree=worktree,
        verify_cmd=verify_cmd,
        max_fix_rounds=max_fix_rounds,
        ephemeral=ephemeral,
        timeout_seconds=timeout_seconds,
    )


def run_flock_loop(
    title: Annotated[
        str,
        Field(description="Human-readable title for the autonomous swarm run."),
    ],
    goal: Annotated[
        str,
        Field(description="Shared objective coordinated across peer workers via the #seq message board."),
    ],
    workers: Annotated[
        List[Dict[str, Any]],
        Field(
            description=(
                "List of worker spec objects containing 'name', 'brief', and optional 'role', 'model', "
                "'profile', 'standby' (bool), 'worktree' (bool), and 'cwd'."
            )
        ),
    ],
    default_cwd: Annotated[
        Optional[str],
        Field(description="Default local working directory inherited by workers that do not specify cwd."),
    ] = None,
    max_rounds: Annotated[
        int,
        Field(ge=1, le=30, description="Maximum peer-to-peer @mention handoff rounds before halting."),
    ] = 6,
    max_wall_seconds: Annotated[
        Optional[float],
        Field(ge=1.0, le=7200.0, description="Optional overall wall-clock budget in seconds for the entire loop."),
    ] = None,
    ephemeral: Annotated[
        bool,
        Field(description="Delete worker Hermes sessions automatically after the loop concludes."),
    ] = False,
    timeout_seconds: Annotated[
        float,
        Field(ge=1.0, le=3600.0, description="Per-turn timeout in seconds for each worker."),
    ] = 300.0,
    mock: Annotated[
        bool,
        Field(description="Execute deterministically using the zero-API mock backend."),
    ] = False,
) -> Dict[str, Any]:
    """Run an autonomous peer-to-peer @mention swarm loop with standby specialists, --resume continuity, and [done] termination."""
    runner = _make_runner(mock=mock, reconcile=False)
    return _run_flock_loop(
        title=title,
        goal=goal,
        workers=workers,
        runner=runner,
        default_cwd=default_cwd,
        max_rounds=max_rounds,
        max_wall_seconds=max_wall_seconds,
        ephemeral=ephemeral,
        timeout_seconds=timeout_seconds,
    )


def spawn_worker(
    prompt: Annotated[
        str,
        Field(description="Initial task prompt delivered via stdin to the new worker session."),
    ],
    name: Annotated[
        Optional[str],
        Field(description="Short human-readable worker name (e.g. 'architect', 'coder-a')."),
    ] = None,
    role: Annotated[
        Optional[str],
        Field(description="Optional cognitive role ('architect', 'builder', 'planner', 'reasoner', 'verifier', 'redteam', 'scout', 'fast', 'utility')."),
    ] = None,
    model: Annotated[
        Optional[str],
        Field(description="Explicit Hermes model alias or model ID (overrides role default when provided)."),
    ] = None,
    provider: Annotated[
        Optional[str],
        Field(description="Optional Hermes provider override."),
    ] = None,
    profile: Annotated[
        str,
        Field(description="Hermes profile name or 'auto' for automatic cross-profile alias routing."),
    ] = "auto",
    reasoning: Annotated[
        Optional[str],
        Field(description="Optional reasoning effort level (e.g. 'low', 'medium', 'high', 'xhigh')."),
    ] = None,
    cwd: Annotated[
        Optional[str],
        Field(description="Local working directory for the worker."),
    ] = None,
    worktree: Annotated[
        bool,
        Field(description="Create an isolated git worktree branch for this worker before starting."),
    ] = False,
    visible: Annotated[
        bool,
        Field(description="Use source='cli' so the session appears in Hermes Desktop UI instead of hidden tool sessions."),
    ] = False,
    ephemeral: Annotated[
        bool,
        Field(description="Automatically delete the Hermes session once output is captured (when wait=True)."),
    ] = False,
    wait: Annotated[
        bool,
        Field(description="Block until the initial turn finishes instead of returning immediately."),
    ] = True,
    timeout_seconds: Annotated[
        float,
        Field(ge=1.0, le=3600.0, description="Wall-clock timeout in seconds for the turn."),
    ] = 600.0,
    mock: Annotated[
        bool,
        Field(description="Execute deterministically using the zero-API mock backend."),
    ] = False,
) -> Dict[str, Any]:
    """Spawn a single JIT Hermes worker session with optional cognitive role routing and git worktree isolation."""
    runner = _make_runner(mock=mock, reconcile=False)
    return runner.spawn_worker(
        prompt=prompt,
        name=name,
        role=role,
        model=model,
        provider=provider,
        profile=profile,
        reasoning=reasoning,
        cwd=cwd,
        worktree=worktree,
        visible=visible,
        ephemeral=ephemeral,
        detached=not wait,
        wait=wait,
        timeout_seconds=timeout_seconds,
    )


def send_to_worker(
    target: Annotated[
        str,
        Field(description="Existing worker_id, worker name, or Hermes session_id to resume."),
    ],
    prompt: Annotated[
        str,
        Field(description="Follow-up prompt delivered to the existing session via --resume."),
    ],
    profile: Annotated[
        Optional[str],
        Field(description="Optional Hermes profile hint when target is a raw session_id."),
    ] = None,
    wait: Annotated[
        bool,
        Field(description="Block until the follow-up turn finishes instead of returning immediately."),
    ] = True,
    timeout_seconds: Annotated[
        float,
        Field(ge=1.0, le=3600.0, description="Wall-clock timeout in seconds for the follow-up turn."),
    ] = 600.0,
    mock: Annotated[
        bool,
        Field(description="Execute deterministically using the zero-API mock backend."),
    ] = False,
) -> Dict[str, Any]:
    """Send a follow-up turn to an existing worker session via Hermes --resume while preserving conversation context."""
    runner = _make_runner(mock=mock, reconcile=False)
    return runner.send_task(
        target=target,
        prompt=prompt,
        profile=profile,
        detached=not wait,
        wait=wait,
        timeout_seconds=timeout_seconds,
    )


def get_flock_status(
    worker_id: Annotated[
        Optional[str],
        Field(description="Optional worker_id, worker name, or session_id to inspect a single worker."),
    ] = None,
    swarm_id: Annotated[
        Optional[str],
        Field(description="Optional swarm_id to inspect one ensemble run, its workers, and its #seq board."),
    ] = None,
    include_events: Annotated[
        bool,
        Field(description="Include recent streaming tool/init event records for returned workers."),
    ] = True,
    include_response: Annotated[
        bool,
        Field(description="Include live streaming text and last_response payloads for returned workers."),
    ] = True,
    include_board: Annotated[
        bool,
        Field(description="Include shared #seq swarm board messages when inspecting a worker or swarm."),
    ] = True,
    mock: Annotated[
        bool,
        Field(description="Read status with mock runner defaults enabled."),
    ] = False,
) -> Dict[str, Any]:
    """Inspect live status, token usage, responses, and shared #seq boards for workers and swarms."""
    runner = _make_runner(mock=mock, reconcile=False)
    return runner.get_status(
        worker_id=worker_id,
        swarm_id=swarm_id,
        include_events=include_events,
        include_response=include_response,
        include_board=include_board,
    )


def cancel_worker(
    target: Annotated[
        str,
        Field(description="worker_id, worker name, or session_id of the running worker to terminate."),
    ],
    delete_session: Annotated[
        bool,
        Field(description="Also delete the worker's Hermes session record after terminating its process."),
    ] = False,
    cleanup_worktree: Annotated[
        bool,
        Field(description="Also remove the worker's isolated git worktree directory if present."),
    ] = False,
    delete_branch: Annotated[
        bool,
        Field(description="Also delete the worker's git branch when cleanup_worktree is true."),
    ] = False,
    mock: Annotated[
        bool,
        Field(description="Operate with mock runner defaults enabled."),
    ] = False,
) -> Dict[str, Any]:
    """Terminate an active worker process cleanly and optionally remove its session and worktree."""
    runner = _make_runner(mock=mock, reconcile=False)
    return runner.cancel_worker(
        target=target,
        delete_session=delete_session,
        cleanup_worktree=cleanup_worktree,
        delete_branch=delete_branch,
    )


def cleanup_sessions(
    target: Annotated[
        Optional[str],
        Field(description="Optional single worker_id, worker name, or session_id to delete."),
    ] = None,
    session_ids: Annotated[
        Optional[List[str]],
        Field(description="Optional list of specific worker IDs or Hermes session IDs to delete."),
    ] = None,
    swarm_id: Annotated[
        Optional[str],
        Field(description="Optional swarm_id whose finished worker sessions should be deleted."),
    ] = None,
    cleanup_bridge: Annotated[
        bool,
        Field(description="Delete all finished flock-tracked sessions when true (never touches non-flock personal sessions)."),
    ] = False,
    cleanup_worktree: Annotated[
        bool,
        Field(description="Remove isolated git worktree directories associated with deleted workers."),
    ] = True,
    delete_branch: Annotated[
        bool,
        Field(description="Also delete associated git branches when cleanup_worktree is true."),
    ] = False,
    discard_if_lost: Annotated[
        bool,
        Field(description="Discard locked/orphaned Hermes turn leases before deleting sessions."),
    ] = False,
    mock: Annotated[
        bool,
        Field(description="Operate with mock runner defaults enabled."),
    ] = False,
) -> Dict[str, Any]:
    """Delete finished flock-tracked Hermes sessions and optionally clean up associated git worktrees."""
    runner = _make_runner(mock=mock, reconcile=False)
    effective_cleanup_bridge = cleanup_bridge
    if not target and not session_ids and not swarm_id and not cleanup_bridge:
        effective_cleanup_bridge = True
    return runner.delete_session(
        target=target,
        session_ids=session_ids,
        swarm_id=swarm_id,
        cleanup_bridge=effective_cleanup_bridge,
        cleanup_worktree=cleanup_worktree,
        delete_branch=delete_branch,
        discard_if_lost=discard_if_lost,
    )


# ── Tool Registry & TDQS Grade-A Metadata ────────────────────────────────────


TOOL_SPECS: List[Dict[str, Any]] = [
    {
        "name": "discover_hermes_catalog",
        "title": "Discover Hermes Profiles and Models",
        "description": (
            "Read local Hermes Agent profiles, configured providers, model aliases, delegation routes, "
            "context lengths, and vision flags with all API keys and secrets automatically redacted. "
            "Use to inspect available raw models and profiles; for auto-mapped cognitive roles (architect, "
            "builder, verifier, scout) use list_roles instead. Read-only with no disk writes or network calls; "
            "returns active_profile, profile_count, profiles, and all_models."
        ),
        "annotations": {
            "title": "Discover Hermes Profiles and Models",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "profile": {
                    "type": "string",
                    "description": "Optional Hermes profile name filter (e.g. 'default', a named profile, or 'all').",
                },
                "include_cached": {
                    "type": "boolean",
                    "default": False,
                    "description": "Include cached remote provider model listings when present on disk.",
                },
                "search": {
                    "type": "string",
                    "description": "Optional case-insensitive substring filter applied to model IDs, aliases, and providers.",
                },
                "limit": {
                    "type": "integer",
                    "default": 50,
                    "minimum": 1,
                    "maximum": 500,
                    "description": "Maximum number of models returned per profile.",
                },
                "mock": {
                    "type": "boolean",
                    "default": False,
                    "description": "Return a deterministic synthetic multi-family catalog without reading host Hermes configs.",
                },
            },
        },
        "handler": discover_hermes_catalog,
    },
    {
        "name": "list_roles",
        "title": "List Cognitive Role Routing Matrix",
        "description": (
            "Resolve the dynamic cognitive role matrix (architect, builder, planner, reasoner, verifier, "
            "redteam, scout, fast, utility) with inferred model families, vision support, and flock.toml overrides. "
            "Use to see which models back each role; to browse raw profiles and model aliases use "
            "discover_hermes_catalog instead. Read-only with no disk writes or network calls; returns backend, role_count, and roles."
        ),
        "annotations": {
            "title": "List Cognitive Role Routing Matrix",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "mock": {
                    "type": "boolean",
                    "default": False,
                    "description": "Resolve the cognitive role matrix against the deterministic multi-family mock pool.",
                },
            },
        },
        "handler": list_roles,
    },
    {
        "name": "run_council",
        "title": "Run Cross-Family Blind Council",
        "description": (
            "Evaluate an architecture, design, or tradeoff question in parallel across distinct model families, "
            "blindly anonymize proposals (Proposal A/B/C with brand tokens stripped), and synthesize a Red-Team Judge verdict. "
            "Use for advisory decisions and design reviews; for competitive code editing in git worktrees use run_code_race, "
            "or for single-branch build-and-audit use run_build_verify. Advisory text-only by default (allow_tools=False); "
            "returns winner, winner_model, winner_family, ranking, consensus, disagreements, risks, synthesized_plan, and post-judge model_map."
        ),
        "annotations": {
            "title": "Run Cross-Family Blind Council",
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": True,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "Architecture, design, or strategy question evaluated independently by cross-family proposers.",
                },
                "preset": {
                    "type": "string",
                    "enum": ["fast", "balanced", "max"],
                    "default": "balanced",
                    "description": "Panel size preset auto-selected across distinct model families ('fast', 'balanced', or 'max').",
                },
                "models": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional explicit list of proposer model IDs, Hermes aliases, or cognitive roles.",
                },
                "judge": {
                    "type": "string",
                    "description": "Optional explicit Red-Team Judge model ID, alias, or role.",
                },
                "cwd": {
                    "type": "string",
                    "description": "Optional local working directory path for proposer context.",
                },
                "allow_tools": {
                    "type": "boolean",
                    "default": False,
                    "description": "Enable coding/filesystem tools for proposers (default false runs advisory text-only proposals).",
                },
                "ephemeral": {
                    "type": "boolean",
                    "default": True,
                    "description": "Delete temporary Hermes worker sessions automatically once the council finishes.",
                },
                "shuffle": {
                    "type": "boolean",
                    "default": True,
                    "description": "Randomly shuffle anonymized Proposal A/B/C ordering before judging to remove position bias.",
                },
                "timeout_seconds": {
                    "type": "number",
                    "default": 300.0,
                    "minimum": 1.0,
                    "maximum": 3600.0,
                    "description": "Per-stage wall-clock timeout in seconds.",
                },
                "mock": {
                    "type": "boolean",
                    "default": False,
                    "description": "Execute using the deterministic zero-API mock backend instead of live Hermes models.",
                },
            },
            "required": ["question"],
        },
        "handler": run_council,
    },
    {
        "name": "run_code_race",
        "title": "Run Isolated Git-Worktree Code Race",
        "description": (
            "Dispatch Best-of-N coding models into isolated git worktrees with optional dependency hydration, "
            "run a deterministic verify_cmd inside each worktree, capture unified diffs from base_sha, and have an "
            "independent cross-family judge rank anonymized candidates. Use for competitive multi-model code generation; "
            "for non-coding design councils use run_council, or use merge_race_winner to integrate a winning branch later. "
            "Creates git worktrees/branches (and merges when auto_merge=True); returns winner_label, winner_branch, candidates, judge, and merge_command."
        ),
        "annotations": {
            "title": "Run Isolated Git-Worktree Code Race",
            "readOnlyHint": False,
            "destructiveHint": True,
            "idempotentHint": False,
            "openWorldHint": True,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Implementation task executed competitively in isolated git worktrees.",
                },
                "repo_dir": {
                    "type": "string",
                    "description": "Local path to the target git repository root.",
                },
                "preset": {
                    "type": "string",
                    "enum": ["fast", "balanced", "max"],
                    "default": "balanced",
                    "description": "Racer count preset across model families ('fast'=2, 'balanced'=2, 'max'=3).",
                },
                "racers": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional explicit list of racer model IDs, aliases, or cognitive roles.",
                },
                "judge": {
                    "type": "string",
                    "description": "Optional explicit cross-family judge model ID, alias, or role.",
                },
                "verify_cmd": {
                    "type": "string",
                    "description": "Optional deterministic shell command (e.g. 'pytest -q') executed inside each candidate worktree.",
                },
                "symlink_deps": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional dependency folders to symlink from repo_dir into each worktree (e.g. ['.venv', 'node_modules']).",
                },
                "copy_files": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional untracked config files to copy into each worktree (e.g. ['.env']).",
                },
                "auto_merge": {
                    "type": "boolean",
                    "default": False,
                    "description": "Automatically merge the winning candidate branch into repo_dir after judging.",
                },
                "merge_strategy": {
                    "type": "string",
                    "enum": ["merge", "cherry-pick"],
                    "default": "merge",
                    "description": "Git integration strategy used when auto_merge is true.",
                },
                "cleanup_losers": {
                    "type": "boolean",
                    "default": False,
                    "description": "Remove non-winning git worktrees after the judge picks a winner.",
                },
                "ephemeral": {
                    "type": "boolean",
                    "default": True,
                    "description": "Delete temporary Hermes chat sessions after collecting diffs while preserving git branches.",
                },
                "timeout_seconds": {
                    "type": "number",
                    "default": 600.0,
                    "minimum": 1.0,
                    "maximum": 3600.0,
                    "description": "Per-stage wall-clock timeout in seconds.",
                },
                "mock": {
                    "type": "boolean",
                    "default": False,
                    "description": "Execute deterministically using real git worktrees and the zero-API mock backend.",
                },
            },
            "required": ["prompt", "repo_dir"],
        },
        "handler": run_code_race,
    },
    {
        "name": "merge_race_winner",
        "title": "Merge Winning Race Worktree Branch",
        "description": (
            "Integrate a winning candidate's isolated git worktree branch into its base repository via git merge or "
            "cherry-pick, auto-committing dirty worktree changes and surfacing any merge conflicts cleanly. "
            "Use after run_code_race to land a chosen candidate; accepts a worker_id, worker name, branch name, or race swarm_id. "
            "Modifies the local git repository (and removes the worktree when cleanup_after=True); returns merged, strategy, merged_sha, and conflicts."
        ),
        "annotations": {
            "title": "Merge Winning Race Worktree Branch",
            "readOnlyHint": False,
            "destructiveHint": True,
            "idempotentHint": False,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Winning candidate worker_id, worker name, worktree branch name, or race swarm_id.",
                },
                "strategy": {
                    "type": "string",
                    "enum": ["merge", "cherry-pick"],
                    "default": "merge",
                    "description": "Git integration strategy into the base repository ('merge' or 'cherry-pick').",
                },
                "commit_message": {
                    "type": "string",
                    "description": "Optional custom git commit message for the merge or auto-committed worktree changes.",
                },
                "cleanup_after": {
                    "type": "boolean",
                    "default": False,
                    "description": "Remove the candidate git worktree directory after a clean merge.",
                },
                "mock": {
                    "type": "boolean",
                    "default": False,
                    "description": "Resolve the target against the mock-enabled runner configuration.",
                },
            },
            "required": ["target"],
        },
        "handler": merge_race_winner,
    },
    {
        "name": "run_build_verify",
        "title": "Run Cross-Family Build-Verify Loop",
        "description": (
            "Execute an iterative Scout (optional) -> Builder -> deterministic verify_cmd -> guaranteed different-family "
            "Adversarial Reviewer -> --resume fix loop until VERDICT: PASS or max_fix_rounds is reached. "
            "Use for structured single-implementation delivery with independent code review; for competitive Best-of-N "
            "implementations use run_code_race, or for open-ended peer collaboration use run_flock_loop. "
            "Edits workspace or worktree files and invokes LLM turns; returns verdict, cross_family, findings, finding_counts, and rounds."
        ),
        "annotations": {
            "title": "Run Cross-Family Build-Verify Loop",
            "readOnlyHint": False,
            "destructiveHint": True,
            "idempotentHint": False,
            "openWorldHint": True,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "Coding or refactoring task executed by the builder and audited by a cross-family reviewer.",
                },
                "cwd": {
                    "type": "string",
                    "description": "Local workspace or git repository directory path.",
                },
                "builder": {
                    "type": "string",
                    "default": "builder",
                    "description": "Builder role name or Hermes model alias (default: 'builder').",
                },
                "verifier": {
                    "type": "string",
                    "description": "Optional explicit reviewer model alias or role; auto-picks a different family when omitted.",
                },
                "scout": {
                    "type": "boolean",
                    "default": False,
                    "description": "Run a fast read-only repository scout stage before building.",
                },
                "fast_verify": {
                    "type": "boolean",
                    "default": False,
                    "description": "Prefer a fast cross-family verifier over heavier reasoning models.",
                },
                "enforce_cross_family": {
                    "type": "boolean",
                    "default": True,
                    "description": "Guarantee the adversarial reviewer comes from a different model family than the builder when >=2 families exist.",
                },
                "worktree": {
                    "type": "boolean",
                    "default": False,
                    "description": "Isolate builder edits inside a dedicated git worktree instead of editing cwd directly.",
                },
                "verify_cmd": {
                    "type": "string",
                    "description": "Optional deterministic test or lint shell command run after each build/fix round.",
                },
                "max_fix_rounds": {
                    "type": "integer",
                    "default": 1,
                    "minimum": 0,
                    "maximum": 10,
                    "description": "Maximum automated --resume fix iterations after a reviewer FAIL verdict.",
                },
                "ephemeral": {
                    "type": "boolean",
                    "default": True,
                    "description": "Delete temporary Hermes sessions once the build-verify loop finishes.",
                },
                "timeout_seconds": {
                    "type": "number",
                    "default": 600.0,
                    "minimum": 1.0,
                    "maximum": 3600.0,
                    "description": "Per-stage wall-clock timeout in seconds.",
                },
                "mock": {
                    "type": "boolean",
                    "default": False,
                    "description": "Execute deterministically using the zero-API mock backend.",
                },
            },
            "required": ["task"],
        },
        "handler": run_build_verify,
    },
    {
        "name": "run_flock_loop",
        "title": "Run Peer-to-Peer @mention Flock Loop",
        "description": (
            "Orchestrate named multi-model workers on a shared #seq message board using @mention handoffs, "
            "on-demand standby specialists (woken only when mentioned), --resume context continuity, and [done] completion. "
            "Use for multi-role collaborative workflows across distinct specialists; for single-worker delegation use "
            "spawn_worker, or for blind design voting use run_council. Spawns workers that may edit files and call external LLMs; "
            "returns swarm_id, stop_reason, rounds_executed, workers, standby_activated, and board."
        ),
        "annotations": {
            "title": "Run Peer-to-Peer @mention Flock Loop",
            "readOnlyHint": False,
            "destructiveHint": True,
            "idempotentHint": False,
            "openWorldHint": True,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {
                    "type": "string",
                    "description": "Human-readable title for the autonomous swarm run.",
                },
                "goal": {
                    "type": "string",
                    "description": "Shared objective coordinated across peer workers via the #seq message board.",
                },
                "workers": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": (
                        "List of worker spec objects containing 'name', 'brief', and optional 'role', 'model', "
                        "'profile', 'standby' (bool), 'worktree' (bool), and 'cwd'."
                    ),
                },
                "default_cwd": {
                    "type": "string",
                    "description": "Default local working directory inherited by workers that do not specify cwd.",
                },
                "max_rounds": {
                    "type": "integer",
                    "default": 6,
                    "minimum": 1,
                    "maximum": 30,
                    "description": "Maximum peer-to-peer @mention handoff rounds before halting.",
                },
                "max_wall_seconds": {
                    "type": "number",
                    "minimum": 1.0,
                    "maximum": 7200.0,
                    "description": "Optional overall wall-clock budget in seconds for the entire loop.",
                },
                "ephemeral": {
                    "type": "boolean",
                    "default": False,
                    "description": "Delete worker Hermes sessions automatically after the loop concludes.",
                },
                "timeout_seconds": {
                    "type": "number",
                    "default": 300.0,
                    "minimum": 1.0,
                    "maximum": 3600.0,
                    "description": "Per-turn timeout in seconds for each worker.",
                },
                "mock": {
                    "type": "boolean",
                    "default": False,
                    "description": "Execute deterministically using the zero-API mock backend.",
                },
            },
            "required": ["title", "goal", "workers"],
        },
        "handler": run_flock_loop,
    },
    {
        "name": "spawn_worker",
        "title": "Spawn JIT Hermes Worker Session",
        "description": (
            "Start a new JIT Hermes worker session routed by cognitive role or explicit model/profile, optionally "
            "isolated inside a dedicated git worktree and executed synchronously (wait=True) or asynchronously. "
            "Use to create a fresh single worker; to continue an existing worker with conversation context use "
            "send_to_worker, or for multi-model topologies use run_council, run_code_race, or run_build_verify. "
            "Spawns a worker process and updates local flock state; returns worker metadata, status, session_id, and last_response."
        ),
        "annotations": {
            "title": "Spawn JIT Hermes Worker Session",
            "readOnlyHint": False,
            "destructiveHint": True,
            "idempotentHint": False,
            "openWorldHint": True,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Initial task prompt delivered via stdin to the new worker session.",
                },
                "name": {
                    "type": "string",
                    "description": "Short human-readable worker name (e.g. 'architect', 'coder-a').",
                },
                "role": {
                    "type": "string",
                    "description": "Optional cognitive role ('architect', 'builder', 'planner', 'reasoner', 'verifier', 'redteam', 'scout', 'fast', 'utility').",
                },
                "model": {
                    "type": "string",
                    "description": "Explicit Hermes model alias or model ID (overrides role default when provided).",
                },
                "provider": {
                    "type": "string",
                    "description": "Optional Hermes provider override.",
                },
                "profile": {
                    "type": "string",
                    "default": "auto",
                    "description": "Hermes profile name or 'auto' for automatic cross-profile alias routing.",
                },
                "reasoning": {
                    "type": "string",
                    "description": "Optional reasoning effort level (e.g. 'low', 'medium', 'high', 'xhigh').",
                },
                "cwd": {
                    "type": "string",
                    "description": "Local working directory for the worker.",
                },
                "worktree": {
                    "type": "boolean",
                    "default": False,
                    "description": "Create an isolated git worktree branch for this worker before starting.",
                },
                "visible": {
                    "type": "boolean",
                    "default": False,
                    "description": "Use source='cli' so the session appears in Hermes Desktop UI instead of hidden tool sessions.",
                },
                "ephemeral": {
                    "type": "boolean",
                    "default": False,
                    "description": "Automatically delete the Hermes session once output is captured (when wait=True).",
                },
                "wait": {
                    "type": "boolean",
                    "default": True,
                    "description": "Block until the initial turn finishes instead of returning immediately.",
                },
                "timeout_seconds": {
                    "type": "number",
                    "default": 600.0,
                    "minimum": 1.0,
                    "maximum": 3600.0,
                    "description": "Wall-clock timeout in seconds for the turn.",
                },
                "mock": {
                    "type": "boolean",
                    "default": False,
                    "description": "Execute deterministically using the zero-API mock backend.",
                },
            },
            "required": ["prompt"],
        },
        "handler": spawn_worker,
    },
    {
        "name": "send_to_worker",
        "title": "Send Follow-Up Prompt to Worker",
        "description": (
            "Deliver a follow-up prompt to an existing idle worker or Hermes session via --resume without losing "
            "prior conversation history or violating frozen-session model rules. Use to iterate on an already-spawned "
            "worker; to start a new session or change models use spawn_worker instead. Executes a model turn that may "
            "modify workspace files; returns updated worker status, turn_count, tokens, and last_response."
        ),
        "annotations": {
            "title": "Send Follow-Up Prompt to Worker",
            "readOnlyHint": False,
            "destructiveHint": True,
            "idempotentHint": False,
            "openWorldHint": True,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Existing worker_id, worker name, or Hermes session_id to resume.",
                },
                "prompt": {
                    "type": "string",
                    "description": "Follow-up prompt delivered to the existing session via --resume.",
                },
                "profile": {
                    "type": "string",
                    "description": "Optional Hermes profile hint when target is a raw session_id.",
                },
                "wait": {
                    "type": "boolean",
                    "default": True,
                    "description": "Block until the follow-up turn finishes instead of returning immediately.",
                },
                "timeout_seconds": {
                    "type": "number",
                    "default": 600.0,
                    "minimum": 1.0,
                    "maximum": 3600.0,
                    "description": "Wall-clock timeout in seconds for the follow-up turn.",
                },
                "mock": {
                    "type": "boolean",
                    "default": False,
                    "description": "Execute deterministically using the zero-API mock backend.",
                },
            },
            "required": ["target", "prompt"],
        },
        "handler": send_to_worker,
    },
    {
        "name": "get_flock_status",
        "title": "Get Live Flock and Worker Status",
        "description": (
            "Read current status, streaming activity, token counts, responses, and shared #seq message boards "
            "for a single worker, one swarm run, or the entire local flock registry. Use to monitor active or completed "
            "runs; to inspect configured models or roles use discover_hermes_catalog or list_roles instead. "
            "Read-only against local registry/telemetry files with no network calls; returns worker or workers, counts, swarms, and board."
        ),
        "annotations": {
            "title": "Get Live Flock and Worker Status",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "worker_id": {
                    "type": "string",
                    "description": "Optional worker_id, worker name, or session_id to inspect a single worker.",
                },
                "swarm_id": {
                    "type": "string",
                    "description": "Optional swarm_id to inspect one ensemble run, its workers, and its #seq board.",
                },
                "include_events": {
                    "type": "boolean",
                    "default": True,
                    "description": "Include recent streaming tool/init event records for returned workers.",
                },
                "include_response": {
                    "type": "boolean",
                    "default": True,
                    "description": "Include live streaming text and last_response payloads for returned workers.",
                },
                "include_board": {
                    "type": "boolean",
                    "default": True,
                    "description": "Include shared #seq swarm board messages when inspecting a worker or swarm.",
                },
                "mock": {
                    "type": "boolean",
                    "default": False,
                    "description": "Read status with mock runner defaults enabled.",
                },
            },
        },
        "handler": get_flock_status,
    },
    {
        "name": "cancel_worker",
        "title": "Cancel Active Worker Process",
        "description": (
            "Terminate a running Hermes worker process tree safely (image-verified on Windows, process-group kill on POSIX) "
            "and optionally delete its session or git worktree. Use to stop an active worker; to purge already-finished "
            "sessions in bulk use cleanup_sessions instead. Modifies local process and registry state with no network calls; "
            "returns updated worker status, subprocess_terminated, and optional cleanup details."
        ),
        "annotations": {
            "title": "Cancel Active Worker Process",
            "readOnlyHint": False,
            "destructiveHint": True,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "worker_id, worker name, or session_id of the running worker to terminate.",
                },
                "delete_session": {
                    "type": "boolean",
                    "default": False,
                    "description": "Also delete the worker's Hermes session record after terminating its process.",
                },
                "cleanup_worktree": {
                    "type": "boolean",
                    "default": False,
                    "description": "Also remove the worker's isolated git worktree directory if present.",
                },
                "delete_branch": {
                    "type": "boolean",
                    "default": False,
                    "description": "Also delete the worker's git branch when cleanup_worktree is true.",
                },
                "mock": {
                    "type": "boolean",
                    "default": False,
                    "description": "Operate with mock runner defaults enabled.",
                },
            },
            "required": ["target"],
        },
        "handler": cancel_worker,
    },
    {
        "name": "cleanup_sessions",
        "title": "Clean Up Finished Flock Sessions",
        "description": (
            "Delete one targeted session, a list of sessions, all finished sessions in a swarm, or all finished "
            "flock-tracked sessions (skipping any currently running workers and never touching unrelated personal sessions) "
            "while optionally removing associated git worktrees. Use for post-run housekeeping; to halt a running worker "
            "use cancel_worker first. Removes local session records and worktrees with no network calls; returns deleted_count, deleted, skipped_running, and errors."
        ),
        "annotations": {
            "title": "Clean Up Finished Flock Sessions",
            "readOnlyHint": False,
            "destructiveHint": True,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Optional single worker_id, worker name, or session_id to delete.",
                },
                "session_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of specific worker IDs or Hermes session IDs to delete.",
                },
                "swarm_id": {
                    "type": "string",
                    "description": "Optional swarm_id whose finished worker sessions should be deleted.",
                },
                "cleanup_bridge": {
                    "type": "boolean",
                    "default": False,
                    "description": "Delete all finished flock-tracked sessions when true (never touches non-flock personal sessions).",
                },
                "cleanup_worktree": {
                    "type": "boolean",
                    "default": True,
                    "description": "Remove isolated git worktree directories associated with deleted workers.",
                },
                "delete_branch": {
                    "type": "boolean",
                    "default": False,
                    "description": "Also delete associated git branches when cleanup_worktree is true.",
                },
                "discard_if_lost": {
                    "type": "boolean",
                    "default": False,
                    "description": "Discard locked/orphaned Hermes turn leases before deleting sessions.",
                },
                "mock": {
                    "type": "boolean",
                    "default": False,
                    "description": "Operate with mock runner defaults enabled.",
                },
            },
        },
        "handler": cleanup_sessions,
    },
]

TOOL_HANDLERS: Dict[str, Callable[..., Dict[str, Any]]] = {
    spec["name"]: spec["handler"] for spec in TOOL_SPECS
}


def _import_mcp_server_class() -> Tuple[Optional[Any], str]:
    """Return (FastMCP/MCPServer class, backend_label) if the official ``mcp`` SDK is installed."""
    try:
        from mcp.server.fastmcp import FastMCP  # type: ignore[import-not-found]

        return FastMCP, "fastmcp"
    except ImportError:
        pass

    try:
        from mcp.server.mcpserver import MCPServer  # type: ignore[import-not-found]

        return MCPServer, "mcpserver"
    except ImportError:
        return None, "stdlib-jsonrpc"


def create_mcp_server() -> Optional[Any]:
    """Build and return an official MCP SDK server (``FastMCP`` or ``MCPServer``) if installed."""
    server_cls, _ = _import_mcp_server_class()
    if server_cls is None:
        return None

    tool_annotations_cls: Optional[Any] = None
    try:
        from mcp.types import ToolAnnotations  # type: ignore[import-not-found]

        tool_annotations_cls = ToolAnnotations
    except ImportError:
        pass

    server = server_cls(SERVER_NAME, instructions=SERVER_INSTRUCTIONS)
    for spec in TOOL_SPECS:
        tool_kwargs: Dict[str, Any] = {
            "name": spec["name"],
            "description": spec["description"],
        }
        if spec.get("title"):
            tool_kwargs["title"] = spec["title"]
        if tool_annotations_cls is not None and spec.get("annotations"):
            tool_kwargs["annotations"] = tool_annotations_cls.model_validate(spec["annotations"])
        try:
            server.tool(**tool_kwargs)(spec["handler"])
        except TypeError:
            tool_kwargs.pop("title", None)
            tool_kwargs.pop("annotations", None)
            server.tool(**tool_kwargs)(spec["handler"])
    return server


def _jsonrpc_result(req_id: Any, result: Any) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(
    req_id: Any,
    code: int,
    message: str,
    data: Optional[Any] = None,
) -> Dict[str, Any]:
    err: Dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def handle_jsonrpc_request(request: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Dispatch a single JSON-RPC 2.0 MCP message and return the response dict or None."""
    if not isinstance(request, dict):
        return _jsonrpc_error(None, -32600, "Invalid Request: expected a JSON object.")

    req_id = request.get("id")
    is_notification = "id" not in request
    method = request.get("method")
    params = request.get("params") or {}

    if not isinstance(method, str):
        if is_notification:
            return None
        return _jsonrpc_error(req_id, -32600, "Invalid Request: missing string 'method'.")

    if method == "initialize":
        client_version = (
            params.get("protocolVersion") if isinstance(params, dict) else None
        ) or PROTOCOL_VERSION
        return _jsonrpc_result(
            req_id,
            {
                "protocolVersion": client_version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": SERVER_NAME, "version": __version__},
                "instructions": SERVER_INSTRUCTIONS,
            },
        )

    if method in ("notifications/initialized", "notifications/cancelled", "initialized"):
        return None

    if method == "ping":
        return None if is_notification else _jsonrpc_result(req_id, {})

    if method == "tools/list":
        tools_payload = [
            {
                "name": spec["name"],
                "title": spec.get("title", spec["name"]),
                "description": spec["description"],
                "inputSchema": spec["inputSchema"],
                "annotations": spec.get("annotations", {}),
            }
            for spec in TOOL_SPECS
        ]
        return None if is_notification else _jsonrpc_result(req_id, {"tools": tools_payload})

    if method == "tools/call":
        if not isinstance(params, dict):
            return _jsonrpc_error(req_id, -32602, "Invalid params: expected an object.")
        tool_name = params.get("name")
        arguments = params.get("arguments") or {}

        if not isinstance(tool_name, str) or tool_name not in TOOL_HANDLERS:
            return _jsonrpc_error(req_id, -32602, f"Unknown tool: {tool_name!r}")
        if not isinstance(arguments, dict):
            return _jsonrpc_error(req_id, -32602, "Tool 'arguments' must be a JSON object.")

        handler = TOOL_HANDLERS[tool_name]
        try:
            result = handler(**arguments)
            payload = {
                "content": [{"type": "text", "text": json.dumps(result, indent=2, ensure_ascii=False)}],
                "structuredContent": result,
                "isError": False,
            }
        except Exception as exc:
            err_payload = {
                "success": False,
                "error": str(exc),
                "error_type": type(exc).__name__,
            }
            payload = {
                "content": [{"type": "text", "text": json.dumps(err_payload, indent=2, ensure_ascii=False)}],
                "structuredContent": err_payload,
                "isError": True,
            }
        return None if is_notification else _jsonrpc_result(req_id, payload)

    if is_notification:
        return None
    return _jsonrpc_error(req_id, -32601, f"Method not found: {method}")


class StdioJsonRpcServer:
    """Zero-dependency pure-Python JSON-RPC 2.0 MCP stdio server.

    Supports both standard MCP newline-delimited JSON messages and LSP-style
    ``Content-Length:`` framed streams, responding in the matching format.
    """

    def __init__(
        self,
        stdin: Optional[TextIO] = None,
        stdout: Optional[TextIO] = None,
    ) -> None:
        self.stdin: TextIO = stdin if stdin is not None else sys.stdin
        self.stdout: TextIO = stdout if stdout is not None else sys.stdout

    def _read_message(self) -> Tuple[Optional[str], bool]:
        while True:
            line = self.stdin.readline()
            if line == "":
                return None, False
            stripped = line.strip()
            if not stripped:
                continue

            if stripped.lower().startswith("content-length:"):
                try:
                    length = int(stripped.split(":", 1)[1].strip())
                except ValueError:
                    return stripped, False
                while True:
                    hdr = self.stdin.readline()
                    if hdr in ("", "\r\n", "\n"):
                        break
                body = self.stdin.read(length)
                return body, True

            return stripped, False

    def _write_message(
        self,
        payload: Union[Dict[str, Any], List[Dict[str, Any]]],
        content_length: bool,
    ) -> None:
        encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        if content_length:
            byte_len = len(encoded.encode("utf-8"))
            self.stdout.write(f"Content-Length: {byte_len}\r\n\r\n{encoded}")
        else:
            self.stdout.write(encoded + "\n")
        self.stdout.flush()

    def serve(self) -> None:
        """Process incoming JSON-RPC 2.0 requests until EOF."""
        while True:
            raw, use_cl = self._read_message()
            if raw is None:
                break
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError as exc:
                self._write_message(
                    _jsonrpc_error(None, -32700, f"Parse error: {exc}"),
                    content_length=use_cl,
                )
                continue

            if isinstance(msg, list):
                responses = [
                    resp for item in msg if (resp := handle_jsonrpc_request(item)) is not None
                ]
                if responses:
                    self._write_message(responses, content_length=use_cl)
                continue

            response = handle_jsonrpc_request(msg)
            if response is not None:
                self._write_message(response, content_length=use_cl)


def run_stdio_fallback(
    stdin: Optional[TextIO] = None,
    stdout: Optional[TextIO] = None,
) -> None:
    """Run the built-in pure-Python stdlib JSON-RPC 2.0 stdio server."""
    if stdin is None:
        try:
            if hasattr(sys.stdin, "reconfigure"):
                sys.stdin.reconfigure(encoding="utf-8", errors="replace")
            elif hasattr(sys.stdin, "buffer"):
                sys.stdin = io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8", errors="replace")
        except Exception:
            pass
    if stdout is None:
        try:
            if hasattr(sys.stdout, "reconfigure"):
                sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            elif hasattr(sys.stdout, "buffer"):
                sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        except Exception:
            pass
    StdioJsonRpcServer(stdin=stdin, stdout=stdout).serve()


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hermes-flock-mcp",
        description="MCP server for hermes-flock (12 tools; FastMCP/MCPServer with stdlib JSON-RPC 2.0 fallback).",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"hermes-flock-mcp {__version__}",
    )
    parser.add_argument(
        "--transport",
        default="stdio",
        choices=["stdio", "sse", "streamable-http"],
        help="MCP transport protocol (default: stdio).",
    )
    parser.add_argument(
        "--fallback",
        "--stdio-fallback",
        dest="force_fallback",
        action="store_true",
        help="Force the pure-Python stdlib JSON-RPC 2.0 stdio transport.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Entry point for the ``hermes-flock-mcp`` console script."""
    args = _build_arg_parser().parse_args(argv)

    if not args.force_fallback:
        server = create_mcp_server()
        if server is not None:
            server.run(transport=args.transport)
            return 0
        if args.transport != "stdio":
            sys.stderr.write(
                "Error: non-stdio transports require the optional 'mcp' package "
                "(pip install 'hermes-flock[mcp]').\n"
            )
            return 1

    run_stdio_fallback()
    return 0


if __name__ == "__main__":
    sys.exit(main())
