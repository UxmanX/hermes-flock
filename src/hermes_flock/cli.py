#!/usr/bin/env python3
"""Command-line interface (``hermes-flock`` / ``hflock``) for multi-agent Hermes orchestration."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .config import generate_starter_config, is_mock_env_enabled, load_config, write_starter_config
from .ensemble import (
    VALID_PRESETS,
    merge_race_winner,
    run_build_verify,
    run_code_race,
    run_council,
    run_flock,
    run_flock_loop,
)
from .roles import list_roles
from .runner import FlockRunner, exec_turn_payload
from .ui_server import serve_ui


def _configure_utf8_stdio() -> None:
    """Ensure UTF-8 stdout/stderr encoding on Windows consoles."""
    for stream in (sys.stdout, sys.stderr):
        try:
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _read_prompt(
    prompt: str | None = None,
    prompt_file: str | None = None,
    positional: str | None = None,
) -> str:
    if prompt_file:
        if prompt_file == "-":
            text = sys.stdin.read()
        else:
            text = Path(prompt_file).read_text(encoding="utf-8-sig", errors="replace")
        if text.strip():
            return text
        raise ValueError(f"Prompt file is empty: {prompt_file}")
    if prompt and prompt.strip():
        return prompt
    if positional and positional.strip():
        return positional
    if not sys.stdin.isatty():
        data = sys.stdin.read()
        if data.strip():
            return data
    raise ValueError("Provide a prompt argument, --prompt/-p, --prompt-file/-f, or piped stdin.")


def _parse_csv(val: str | None) -> list[str] | None:
    if not val:
        return None
    items = [s.strip() for s in str(val).split(",") if s.strip()]
    return items or None


def _build_mock_catalog() -> dict[str, Any]:
    """Return a clean synthetic multi-family catalog when ``discover --mock`` is invoked."""
    models = [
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
    return {
        "active_profile": "mock",
        "profile_count": 1,
        "mock": True,
        "profiles": [
            {
                "profile": "mock",
                "is_active": True,
                "default_model": "claude-opus-4",
                "default_provider": "anthropic",
                "aliases": {m["alias"]: m["model_id"] for m in models},
                "delegation_routes": [],
                "enabled_plugins": [],
            }
        ],
        "all_models": models,
    }


def _emit(data: Any, as_json: bool) -> None:
    if as_json:
        print(json.dumps(data, indent=2, ensure_ascii=False))
        return

    if isinstance(data, dict) and "roles" in data:
        print("Hermes Flock Cognitive Role Routing Matrix:")
        for r in data["roles"]:
            extras: list[str] = []
            if r.get("context_length"):
                extras.append(f"ctx={int(r['context_length']) // 1000:,}K")
            if r.get("supports_vision") is False:
                extras.append("text-only")
            if r.get("supported_reasoning"):
                extras.append("efforts=" + "/".join(r["supported_reasoning"]))
            extra_str = (" | " + " | ".join(extras)) if extras else ""
            print(
                f"  {r['role']:<12} -> {str(r.get('model') or 'default'):<18} "
                f"({r.get('family', 'other'):<10} | profile={r.get('profile', 'default')}{extra_str})"
            )
            if r.get("purpose"):
                print(f"                  {r['purpose']}")
        return

    if isinstance(data, dict) and "profiles" in data:
        print(
            f"Active profile: {data.get('active_profile')} "
            f"(profiles={data.get('profile_count', len(data['profiles']))}, "
            f"models={len(data.get('all_models') or [])})"
        )
        for p in data["profiles"]:
            mark = "*" if p.get("is_active") else " "
            aliases = ", ".join(sorted((p.get("aliases") or {}).keys())) or "(none)"
            print(
                f" {mark} {p['profile']}: default={p.get('default_model')} "
                f"({p.get('default_provider') or 'auto'})"
            )
            print(f"     aliases: {aliases}")
            droutes = [r["name"] for r in (p.get("delegation_routes") or []) if r.get("name")]
            if droutes:
                print(f"     delegation_routes: {', '.join(droutes)}")
            plugins = p.get("enabled_plugins") or []
            if plugins:
                print(f"     plugins: {', '.join(plugins)}")
        return

    if isinstance(data, dict) and data.get("mode") == "council":
        print(
            f"=== Council ({data.get('preset')}) run={data.get('swarm_id')} "
            f"winner={data.get('winner')} ({data.get('winner_model')} / {data.get('winner_family')}) ==="
        )
        for label, item in (data.get("model_map") or {}).items():
            print(
                f"  {label}: {item.get('model')} ({item.get('family')}/{item.get('profile')}) "
                f"status={item.get('status')}"
            )
        plan = data.get("synthesized_plan") or (data.get("judge") or {}).get("verdict_and_synthesis")
        if plan:
            print(f"\n--- Judge Synthesis ---\n{plan}")
        return

    if isinstance(data, dict) and data.get("mode") == "race":
        print(
            f"=== Race ({data.get('preset')}) run={data.get('swarm_id')} "
            f"winner={data.get('winner_label')} ({data.get('winner_model')}) ==="
        )
        for label, c in (data.get("candidates") or {}).items():
            v = c.get("verify")
            v_str = f"verify={'PASS' if v['passed'] else 'FAIL'}" if v else "verify=none"
            print(
                f"  {label}: {c.get('model')} ({c.get('family')}) {v_str} "
                f"+{c.get('insertions', 0)}/-{c.get('deletions', 0)} branch={c.get('worktree_branch')}"
            )
        if data.get("merge_command"):
            print(f"\nNext step: {data['merge_command']}")
        j = data.get("judge") or {}
        if j.get("verdict") or j.get("error"):
            print(f"\n--- Judge ({j.get('model')}) ---\n{j.get('verdict') or j.get('error')}")
        return

    if isinstance(data, dict) and data.get("mode") == "build_verify":
        b = data.get("builder") or {}
        print(
            f"=== Build-Verify verdict={data.get('verdict')} cross_family={data.get('cross_family')} "
            f"builder={b.get('model')} verifier={data.get('verifier_model')} ==="
        )
        for rnd in data.get("rounds") or []:
            v = rnd.get("verifier") or {}
            print(f"  Round {rnd.get('round')}: {v.get('verdict')}")
        return

    if isinstance(data, dict) and data.get("mode") == "flock_loop":
        print(
            f"=== Flock-Loop '{data.get('title')}' run={data.get('swarm_id')} "
            f"stop_reason={data.get('stop_reason')} rounds={data.get('rounds_executed')} ==="
        )
        for entry in (data.get("board") or [])[-10:]:
            print(f"  #{entry.get('seq')} [{entry.get('sender')} -> {entry.get('to')}]: {entry.get('text')}")
        return

    if isinstance(data, dict) and "worker" in data and isinstance(data["worker"], dict):
        w = data["worker"]
        print(
            f"Worker {w.get('worker_id')} ({w.get('name')}): status={w.get('status')} "
            f"profile={w.get('profile')} model={w.get('resolved_model') or w.get('requested_model')} "
            f"family={w.get('family')} session={w.get('session_id')}"
        )
        if w.get("last_response"):
            print("\n--- Response ---\n" + str(w["last_response"]))
        if w.get("last_error"):
            print("\n--- Error ---\n" + str(w["last_error"]))
        return

    if isinstance(data, dict) and "config_path" in data and "created" in data:
        print(f"Wrote starter config: {data['config_path']}")
        return

    print(json.dumps(data, indent=2, ensure_ascii=False))


def _make_common_parent() -> argparse.ArgumentParser:
    """Shared flags accepted after any subcommand without overriding root values."""
    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument(
        "--json",
        dest="json",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Emit structured JSON output to stdout.",
    )
    parent.add_argument(
        "--mock",
        dest="mock",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Run with the deterministic zero-API mock backend (no Hermes install or API keys needed).",
    )
    parent.add_argument(
        "--config",
        dest="config",
        default=argparse.SUPPRESS,
        help="Explicit path to a flock.toml configuration file.",
    )
    return parent


def build_parser() -> argparse.ArgumentParser:
    common = _make_common_parent()
    p = argparse.ArgumentParser(
        prog="hermes-flock",
        description=(
            "Zero-daemon JIT multi-agent orchestrator for Hermes Agent: cross-family councils, "
            "isolated git-worktree coding races, build-verify loops, @mention flocks & live Web UI."
        ),
    )
    p.add_argument("--version", action="version", version=f"hermes-flock {__version__}")
    p.add_argument("--json", action="store_true", default=False, help="Emit structured JSON output.")
    p.add_argument(
        "--mock",
        action="store_true",
        default=False,
        help="Run with the deterministic zero-API mock backend.",
    )
    p.add_argument("--config", default=None, help="Explicit path to flock.toml.")
    sub = p.add_subparsers(dest="cmd", required=True)

    # init
    p_init = sub.add_parser(
        "init", parents=[common], help="Generate a starter flock.toml tailored to discovered Hermes models"
    )
    p_init.add_argument("-o", "--output", default="flock.toml", help="Destination path (default: flock.toml)")
    p_init.add_argument("-f", "--force", "--overwrite", dest="overwrite", action="store_true", help="Overwrite existing config")
    p_init.add_argument("--stdout", action="store_true", help="Print starter TOML to stdout without writing a file")

    # discover (alias: models)
    p_disc = sub.add_parser(
        "discover",
        aliases=["models"],
        parents=[common],
        help="Discover sanitized Hermes profiles, providers, model aliases, and delegation routes",
    )
    p_disc.add_argument("--profile", default=None, help="Profile name filter or 'all'")
    p_disc.add_argument("--cached", action="store_true", help="Include cached remote provider models")
    p_disc.add_argument("--search", default=None, help="Case-insensitive substring filter")
    p_disc.add_argument("--limit", type=int, default=50, help="Maximum models per profile")

    # roles
    sub.add_parser(
        "roles",
        parents=[common],
        help="Show the dynamic cognitive role routing matrix and inferred model families",
    )

    # council
    p_co = sub.add_parser(
        "council",
        parents=[common],
        help="Cross-family architecture/decision council with blind anonymization and Red-Team Judge",
    )
    p_co.add_argument("prompt_pos", nargs="?", default=None, help="Design question or decision prompt")
    p_co.add_argument("-p", "--prompt", default=None, help="Design question or decision prompt")
    p_co.add_argument("-f", "--prompt-file", default=None, help="Read prompt from file ('-' for stdin)")
    p_co.add_argument("--preset", choices=list(VALID_PRESETS), default="balanced")
    p_co.add_argument("--models", "--proposers", dest="models", default=None, help="Comma-separated model aliases or roles")
    p_co.add_argument("--judge", default=None, help="Explicit judge model alias or role")
    p_co.add_argument("--cwd", default=None, help="Working directory")
    p_co.add_argument("--visible", action="store_true", help="Make sessions visible in Hermes Desktop")
    p_co.add_argument("--allow-tools", action="store_true", help="Allow coding tools for council proposers")
    p_co.add_argument("--keep-sessions", action="store_true", help="Keep Hermes sessions after completion")
    p_co.add_argument("--no-shuffle", action="store_true", help="Keep deterministic proposal ordering")
    p_co.add_argument("--shuffle-seed", type=int, default=None, help="Optional RNG seed for proposal shuffling")
    p_co.add_argument("--max-turns", type=int, default=None)
    p_co.add_argument("--timeout", type=float, default=300.0)

    # race
    p_ra = sub.add_parser(
        "race",
        parents=[common],
        help="Competitive Best-of-N coding in isolated git worktrees with verification and blind judging",
    )
    p_ra.add_argument("prompt_pos", nargs="?", default=None, help="Coding task prompt")
    p_ra.add_argument("-p", "--prompt", default=None, help="Coding task prompt")
    p_ra.add_argument("-f", "--prompt-file", default=None, help="Read prompt from file ('-' for stdin)")
    p_ra.add_argument("--repo", default=".", help="Target git repository root (default: current directory)")
    p_ra.add_argument("--preset", choices=list(VALID_PRESETS), default="balanced")
    p_ra.add_argument("--racers", default=None, help="Comma-separated racer model aliases or roles")
    p_ra.add_argument("--judge", default=None, help="Explicit judge model alias or role")
    p_ra.add_argument("--verify-cmd", default=None, help="Deterministic test/build command to run in each worktree")
    p_ra.add_argument("--verify-timeout", type=int, default=120, help="Timeout in seconds for --verify-cmd")
    p_ra.add_argument("--symlink-deps", default=None, help="Comma-separated dependency paths to symlink into worktrees")
    p_ra.add_argument("--copy-env", default=None, help="Comma-separated env/config files to copy into worktrees")
    p_ra.add_argument("--copy-files", default=None, help="Comma-separated extra files to copy into worktrees")
    p_ra.add_argument("--auto-merge", action="store_true", help="Automatically merge winning branch into repo")
    p_ra.add_argument("--merge-strategy", choices=["merge", "cherry-pick"], default="merge")
    p_ra.add_argument("--cleanup-losers", action="store_true", help="Remove losing git worktrees after judging")
    p_ra.add_argument("--visible", action="store_true")
    p_ra.add_argument("--keep-sessions", action="store_true")
    p_ra.add_argument("--no-shuffle", action="store_true")
    p_ra.add_argument("--shuffle-seed", type=int, default=None)
    p_ra.add_argument("--max-turns", type=int, default=None)
    p_ra.add_argument("--timeout", type=float, default=600.0)

    # merge
    p_me = sub.add_parser(
        "merge",
        parents=[common],
        help="Merge a winning race candidate worktree branch cleanly into its base repository",
    )
    p_me.add_argument("target", help="worker_id, worker name, worktree branch, or race swarm_id")
    p_me.add_argument("--strategy", choices=["merge", "cherry-pick"], default="merge")
    p_me.add_argument("-m", "--message", default=None, help="Optional commit message")
    p_me.add_argument("--cleanup", action="store_true", help="Remove worktree directory after successful merge")

    # build-verify
    p_bv = sub.add_parser(
        "build-verify",
        parents=[common],
        help="Optional Scout -> Builder -> deterministic check -> Cross-Family Reviewer -> Fix loop",
    )
    p_bv.add_argument("prompt_pos", nargs="?", default=None, help="Implementation task prompt")
    p_bv.add_argument("-p", "--prompt", default=None)
    p_bv.add_argument("-f", "--prompt-file", default=None)
    p_bv.add_argument("--cwd", default=None)
    p_bv.add_argument("--builder", default="builder", help="Builder role or model alias (default: builder)")
    p_bv.add_argument("--verifier", default=None, help="Explicit verifier role or model alias")
    p_bv.add_argument(
        "--scout",
        nargs="?",
        const=True,
        default=False,
        help="Run a read-only scout stage first (optionally specify scout model/role)",
    )
    p_bv.add_argument("--fast-verify", action="store_true", help="Prefer fast cross-family verifier")
    p_bv.add_argument("--no-enforce-cross-family", action="store_true", help="Allow same-family reviewer")
    p_bv.add_argument("--worktree", action="store_true", help="Run builder in an isolated git worktree")
    p_bv.add_argument("--symlink-deps", default=None)
    p_bv.add_argument("--copy-files", default=None)
    p_bv.add_argument("--verify-cmd", default=None)
    p_bv.add_argument("--verify-timeout", type=int, default=120)
    p_bv.add_argument("--max-fix-rounds", type=int, default=1)
    p_bv.add_argument("--require-vision", action="store_true")
    p_bv.add_argument("--visible", action="store_true")
    p_bv.add_argument("--keep-sessions", action="store_true")
    p_bv.add_argument("--max-turns", type=int, default=None)
    p_bv.add_argument("--timeout", type=float, default=600.0)

    # flock-loop (alias: swarm-loop)
    p_fl = sub.add_parser(
        "flock-loop",
        aliases=["swarm-loop"],
        parents=[common],
        help="Peer-to-peer @mention autonomous swarm loop with standby specialists",
    )
    p_fl.add_argument("--title", required=True, help="Flock run title")
    p_fl.add_argument("--goal", required=True, help="High-level objective")
    p_fl.add_argument(
        "--workers-file",
        required=True,
        help="JSON file containing worker specs [{name, role/model, brief, standby, worktree}]",
    )
    p_fl.add_argument("--max-rounds", type=int, default=6)
    p_fl.add_argument("--max-wall-seconds", type=float, default=None)
    p_fl.add_argument("--cwd", default=None)
    p_fl.add_argument("--visible", action="store_true")
    p_fl.add_argument("--ephemeral", action="store_true")
    p_fl.add_argument("--timeout", type=float, default=300.0)

    # flock (alias: swarm)
    p_fk = sub.add_parser(
        "flock",
        aliases=["swarm"],
        parents=[common],
        help="Parallel fan-out of independent task slices with optional cross-family synthesis",
    )
    p_fk.add_argument("--title", required=True)
    p_fk.add_argument("--tasks-file", required=True, help="JSON file containing a list of task objects")
    p_fk.add_argument("-m", "--default-model", default=None)
    p_fk.add_argument("--default-provider", default=None)
    p_fk.add_argument("--default-profile", default="auto")
    p_fk.add_argument("--default-reasoning", default=None)
    p_fk.add_argument("--default-cwd", default=None)
    p_fk.add_argument("--symlink-deps", default=None)
    p_fk.add_argument("--copy-files", default=None)
    p_fk.add_argument("--synthesize", action="store_true", help="Synthesize worker outputs via a cross-family judge")
    p_fk.add_argument("--synthesizer", default=None, help="Explicit synthesizer model or role")
    p_fk.add_argument("--synthesis-prompt", default=None, help="Custom synthesis instruction")
    p_fk.add_argument("--visible", action="store_true")
    p_fk.add_argument("--no-yolo", action="store_true")
    p_fk.add_argument("--ephemeral", action="store_true")
    p_fk.add_argument("--wait", action="store_true", default=True, help="Wait for all workers to finish (default)")
    p_fk.add_argument("--no-wait", action="store_true", help="Return immediately after spawning workers")
    p_fk.add_argument("--timeout", type=float, default=600.0)

    # spawn
    p_sp = sub.add_parser("spawn", parents=[common], help="Start a single JIT Hermes worker session")
    p_sp.add_argument("prompt_pos", nargs="?", default=None)
    p_sp.add_argument("-p", "--prompt", default=None)
    p_sp.add_argument("-f", "--prompt-file", default=None)
    p_sp.add_argument("-n", "--name", default=None)
    p_sp.add_argument("--role", default=None, help="Cognitive role (architect, builder, verifier, scout, etc.)")
    p_sp.add_argument("-m", "--model", default=None)
    p_sp.add_argument("--provider", default=None)
    p_sp.add_argument("--profile", default="auto")
    p_sp.add_argument("--reasoning", default=None)
    p_sp.add_argument("--cwd", default=None)
    p_sp.add_argument("--worktree", action="store_true")
    p_sp.add_argument("--symlink-deps", default=None)
    p_sp.add_argument("--copy-files", default=None)
    p_sp.add_argument("--visible", action="store_true")
    p_sp.add_argument("--source", choices=["cli", "tool", "oneshot"], default=None)
    p_sp.add_argument("--title", default=None)
    p_sp.add_argument("--toolsets", default=None)
    p_sp.add_argument("--skills", default=None)
    p_sp.add_argument("--max-turns", type=int, default=None)
    p_sp.add_argument("--no-yolo", action="store_true")
    p_sp.add_argument("--ephemeral", action="store_true")
    p_sp.add_argument("--wait", action="store_true")
    p_sp.add_argument("--timeout", type=float, default=600.0)

    # send
    p_se = sub.add_parser("send", parents=[common], help="Send a follow-up prompt to an existing worker via --resume")
    p_se.add_argument("target", help="worker_id, worker name, or session_id")
    p_se.add_argument("prompt_pos", nargs="?", default=None)
    p_se.add_argument("-p", "--prompt", default=None)
    p_se.add_argument("-f", "--prompt-file", default=None)
    p_se.add_argument("--profile", default=None)
    p_se.add_argument("--wait", action="store_true")
    p_se.add_argument("--timeout", type=float, default=600.0)

    # status
    p_st = sub.add_parser("status", parents=[common], help="Inspect live status of a worker, swarm, or entire flock")
    p_st.add_argument("--worker", default=None, help="worker_id, name, or session_id")
    p_st.add_argument("--swarm", default=None, help="Filter by swarm_id")
    p_st.add_argument("--no-events", action="store_true")
    p_st.add_argument("--no-response", action="store_true")
    p_st.add_argument("--no-board", action="store_true")

    # wait
    p_wt = sub.add_parser("wait", parents=[common], help="Block until target worker(s) or a swarm complete")
    p_wt.add_argument("targets", nargs="*")
    p_wt.add_argument("--swarm", default=None)
    p_wt.add_argument("--mode", choices=["any", "all"], default="any")
    p_wt.add_argument("--timeout", type=float, default=120.0)

    # cancel
    p_ca = sub.add_parser("cancel", parents=[common], help="Terminate a running worker and optionally clean up")
    p_ca.add_argument("target", help="worker_id, worker name, or session_id")
    p_ca.add_argument("--delete-session", action="store_true")
    p_ca.add_argument("--cleanup-worktree", action="store_true")
    p_ca.add_argument("--delete-branch", action="store_true")

    # switch-model
    p_sm = sub.add_parser(
        "switch-model",
        parents=[common],
        help="Hand off an idle worker to another model while preserving context & worktree",
    )
    p_sm.add_argument("target")
    p_sm.add_argument("-m", "--model", required=True)
    p_sm.add_argument("--provider", default=None)
    p_sm.add_argument("--profile", default="auto")
    p_sm.add_argument("--reasoning", default=None)
    p_sm.add_argument("--no-context", action="store_true")
    p_sm.add_argument("--delete-old", action="store_true")
    p_sm.add_argument("-p", "--prompt", default=None)
    p_sm.add_argument("--wait", action="store_true")
    p_sm.add_argument("--timeout", type=float, default=600.0)

    # sessions
    p_sess = sub.add_parser("sessions", parents=[common], help="List, read, rename, delete, or clean up sessions")
    ssub = p_sess.add_subparsers(dest="sessions_cmd", required=True)

    sl = ssub.add_parser("list", parents=[common], help="List flock or Hermes sessions")
    sl.add_argument("--profile", default=None)
    sl.add_argument("--bridge-only", action="store_true")
    sl.add_argument("--source", default=None)
    sl.add_argument("--search", default=None)
    sl.add_argument("--limit", type=int, default=30)

    sr = ssub.add_parser("read", parents=[common], help="Read a worker/session transcript")
    sr.add_argument("target")
    sr.add_argument("--profile", default=None)
    sr.add_argument("--max-messages", type=int, default=50)

    sd = ssub.add_parser("delete", parents=[common], help="Delete specific sessions or a swarm")
    sd.add_argument("targets", nargs="*")
    sd.add_argument("--swarm", default=None)
    sd.add_argument("--profile", default=None)
    sd.add_argument("--keep-worktree", action="store_true")
    sd.add_argument("--delete-branch", action="store_true")
    sd.add_argument("--discard-if-lost", action="store_true")

    sren = ssub.add_parser("rename", parents=[common], help="Rename a session")
    sren.add_argument("target")
    sren.add_argument("title")
    sren.add_argument("--profile", default=None)

    scl = ssub.add_parser("cleanup", parents=[common], help="Delete all finished flock-tracked sessions")
    scl.add_argument("--keep-worktree", action="store_true")
    scl.add_argument("--delete-branch", action="store_true")
    scl.add_argument("--discard-if-lost", action="store_true")

    # worktree
    p_wtr = sub.add_parser("worktree", parents=[common], help="Inspect or remove a worker git worktree")
    wsub = p_wtr.add_subparsers(dest="wt_cmd", required=True)
    wtd = wsub.add_parser("diff", parents=[common], help="Inspect unified diff from base_sha for a worker worktree")
    wtd.add_argument("target")
    wtr = wsub.add_parser("remove", parents=[common], help="Remove a worker git worktree")
    wtr.add_argument("target")
    wtr.add_argument("--delete-branch", action="store_true")

    # ui
    p_ui = sub.add_parser("ui", parents=[common], help="Launch the standalone local Hermes Flock Web Dashboard")
    p_ui.add_argument("--demo", action="store_true", help="Start in rich built-in multi-family demo preview mode")
    p_ui.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_ui.add_argument("--port", type=int, default=8765, help="Bind port (0 for ephemeral port, default: 8765)")
    p_ui.add_argument("--no-open", action="store_true", help="Do not automatically open the browser")
    p_ui.add_argument("--telemetry-path", default=None, help="Explicit path to flock_live.json")
    p_ui.add_argument("--state-path", default=None, help="Explicit path to flock_state.json")

    return p


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_stdio()
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    if "_exec-turn" in raw_argv and not any(h in raw_argv for h in ("-h", "--help")):
        ep = argparse.ArgumentParser(prog="hermes-flock _exec-turn", add_help=False)
        ep.add_argument("--json", action="store_true")
        ep.add_argument("_cmd")
        ep.add_argument("--payload", required=True)
        e_args = ep.parse_args(raw_argv)
        _emit(exec_turn_payload(e_args.payload), e_args.json)
        return 0

    parser = build_parser()
    args = parser.parse_args(raw_argv)
    as_json = bool(getattr(args, "json", False))
    use_mock = bool(getattr(args, "mock", False)) or is_mock_env_enabled()
    config_path = getattr(args, "config", None)

    try:
        if args.cmd == "ui":
            serve_ui(
                telemetry_path=args.telemetry_path,
                host=args.host,
                port=args.port,
                demo=bool(args.demo),
                open_browser=not args.no_open,
                state_path=args.state_path,
                blocking=True,
            )
            return 0

        cfg = load_config(config_path) if config_path else load_config()
        if use_mock:
            cfg.backend = "mock"
        backend = "mock" if use_mock else cfg.backend
        reconcile = args.cmd not in ("init", "discover", "models", "roles", "status")
        runner = FlockRunner(config=cfg, backend=backend, reconcile=reconcile)

        if args.cmd == "init":
            catalog = _build_mock_catalog() if runner.is_mock else runner.discover_catalog()
            if args.stdout:
                content = generate_starter_config(catalog)
                if as_json:
                    _emit({"content": content, "written": False}, True)
                else:
                    print(content)
                return 0
            written = write_starter_config(args.output, catalog=catalog, overwrite=bool(args.overwrite))
            res: Any = {
                "created": True,
                "config_path": str(written),
                "backend": backend,
                "profiles_discovered": catalog.get("profile_count", 0),
            }
        elif args.cmd in ("discover", "models"):
            if runner.is_mock:
                res = _build_mock_catalog()
            else:
                res = runner.discover_catalog(
                    profile=args.profile,
                    include_cached=args.cached,
                    search=args.search,
                    limit=args.limit,
                )
        elif args.cmd == "roles":
            catalog = None if runner.is_mock else runner.discover_catalog()
            res = {
                "backend": backend,
                "roles": list_roles(catalog=catalog, config=cfg, mock=runner.is_mock),
            }
        elif args.cmd == "council":
            res = run_council(
                _read_prompt(args.prompt, args.prompt_file, args.prompt_pos),
                runner=runner,
                preset=args.preset,
                models=_parse_csv(args.models),
                judge=args.judge,
                cwd=args.cwd,
                visible=args.visible,
                allow_tools=args.allow_tools,
                ephemeral=not args.keep_sessions,
                shuffle=not args.no_shuffle,
                shuffle_seed=args.shuffle_seed,
                max_turns=args.max_turns,
                timeout_seconds=args.timeout,
            )
        elif args.cmd == "race":
            res = run_code_race(
                _read_prompt(args.prompt, args.prompt_file, args.prompt_pos),
                repo_dir=args.repo,
                runner=runner,
                racers=_parse_csv(args.racers),
                preset=args.preset,
                judge=args.judge,
                verify_cmd=args.verify_cmd,
                verify_timeout=args.verify_timeout,
                symlink_deps=_parse_csv(args.symlink_deps),
                copy_env=_parse_csv(args.copy_env),
                copy_files=_parse_csv(args.copy_files),
                auto_merge=args.auto_merge,
                merge_strategy=args.merge_strategy,
                cleanup_losers=args.cleanup_losers,
                visible=args.visible,
                ephemeral=not args.keep_sessions,
                shuffle=not args.no_shuffle,
                shuffle_seed=args.shuffle_seed,
                max_turns=args.max_turns,
                timeout_seconds=args.timeout,
            )
        elif args.cmd == "merge":
            res = merge_race_winner(
                args.target,
                runner=runner,
                strategy=args.strategy,
                commit_message=args.message,
                cleanup_after=args.cleanup,
            )
        elif args.cmd == "build-verify":
            res = run_build_verify(
                _read_prompt(args.prompt, args.prompt_file, args.prompt_pos),
                runner=runner,
                cwd=args.cwd,
                builder=args.builder,
                verifier=args.verifier,
                scout=args.scout,
                fast_verify=args.fast_verify,
                enforce_cross_family=not args.no_enforce_cross_family,
                worktree=args.worktree,
                symlink_deps=_parse_csv(args.symlink_deps),
                copy_files=_parse_csv(args.copy_files),
                verify_cmd=args.verify_cmd,
                verify_timeout=args.verify_timeout,
                max_fix_rounds=args.max_fix_rounds,
                require_vision=args.require_vision,
                visible=args.visible,
                ephemeral=not args.keep_sessions,
                max_turns=args.max_turns,
                timeout_seconds=args.timeout,
            )
        elif args.cmd in ("flock-loop", "swarm-loop"):
            workers = json.loads(Path(args.workers_file).read_text(encoding="utf-8-sig"))
            res = run_flock_loop(
                title=args.title,
                goal=args.goal,
                workers=workers,
                runner=runner,
                default_cwd=args.cwd,
                max_rounds=args.max_rounds,
                max_wall_seconds=args.max_wall_seconds,
                visible=args.visible,
                ephemeral=args.ephemeral,
                timeout_seconds=args.timeout,
            )
        elif args.cmd in ("flock", "swarm"):
            tasks = json.loads(Path(args.tasks_file).read_text(encoding="utf-8-sig"))
            do_wait = not bool(args.no_wait)
            res = run_flock(
                title=args.title,
                tasks=tasks,
                runner=runner,
                default_model=args.default_model,
                default_provider=args.default_provider,
                default_profile=args.default_profile,
                default_reasoning=args.default_reasoning,
                default_cwd=args.default_cwd,
                symlink_deps=_parse_csv(args.symlink_deps),
                copy_files=_parse_csv(args.copy_files),
                synthesize=args.synthesize,
                synthesizer=args.synthesizer,
                synthesis_prompt=args.synthesis_prompt,
                visible=args.visible,
                yolo=not args.no_yolo,
                ephemeral=args.ephemeral,
                wait=do_wait,
                timeout_seconds=args.timeout,
            )
        elif args.cmd == "spawn":
            res = runner.spawn_worker(
                prompt=_read_prompt(args.prompt, args.prompt_file, args.prompt_pos),
                name=args.name,
                role=args.role,
                model=args.model,
                provider=args.provider,
                profile=args.profile,
                reasoning=args.reasoning,
                cwd=args.cwd,
                worktree=args.worktree,
                symlink_deps=_parse_csv(args.symlink_deps),
                copy_files=_parse_csv(args.copy_files),
                visible=args.visible,
                source=args.source,
                title=args.title,
                toolsets=_parse_csv(args.toolsets),
                skills=_parse_csv(args.skills),
                max_turns=args.max_turns,
                yolo=not args.no_yolo,
                ephemeral=args.ephemeral,
                detached=not args.wait,
                wait=args.wait,
                timeout_seconds=args.timeout,
            )
        elif args.cmd == "send":
            res = runner.send_task(
                target=args.target,
                prompt=_read_prompt(args.prompt, args.prompt_file, args.prompt_pos),
                profile=args.profile,
                detached=not args.wait,
                wait=args.wait,
                timeout_seconds=args.timeout,
            )
        elif args.cmd == "status":
            res = runner.get_status(
                worker_id=args.worker,
                swarm_id=args.swarm,
                include_events=not args.no_events,
                include_response=not args.no_response,
                include_board=not args.no_board,
            )
        elif args.cmd == "wait":
            res = runner.wait_workers(
                worker_ids=args.targets or None,
                swarm_id=args.swarm,
                mode=args.mode,
                timeout_seconds=args.timeout,
            )
        elif args.cmd == "cancel":
            res = runner.cancel_worker(
                args.target,
                delete_session=args.delete_session,
                cleanup_worktree=args.cleanup_worktree,
                delete_branch=args.delete_branch,
            )
        elif args.cmd == "switch-model":
            res = runner.switch_model(
                target=args.target,
                model=args.model,
                provider=args.provider,
                profile=args.profile,
                reasoning=args.reasoning,
                carry_context=not args.no_context,
                delete_old_session=args.delete_old,
                prompt=args.prompt,
                detached=not args.wait,
                wait=args.wait,
                timeout_seconds=args.timeout,
            )
        elif args.cmd == "sessions":
            if args.sessions_cmd == "list":
                res = runner.list_sessions(
                    profile=args.profile,
                    bridge_only=args.bridge_only,
                    source=args.source,
                    search=args.search,
                    limit=args.limit,
                )
            elif args.sessions_cmd == "read":
                res = runner.read_session(
                    args.target,
                    profile=args.profile,
                    max_messages=args.max_messages,
                )
            elif args.sessions_cmd == "delete":
                res = runner.delete_session(
                    session_ids=args.targets or None,
                    swarm_id=args.swarm,
                    profile=args.profile,
                    cleanup_worktree=not args.keep_worktree,
                    delete_branch=args.delete_branch,
                    discard_if_lost=args.discard_if_lost,
                )
            elif args.sessions_cmd == "rename":
                res = runner.manage_session(
                    "rename",
                    target=args.target,
                    profile=args.profile,
                    title=args.title,
                )
            else:
                res = runner.delete_session(
                    cleanup_bridge=True,
                    cleanup_worktree=not args.keep_worktree,
                    delete_branch=args.delete_branch,
                    discard_if_lost=args.discard_if_lost,
                )
        elif args.cmd == "worktree":
            act = "worktree_diff" if args.wt_cmd == "diff" else "worktree_remove"
            res = runner.manage_session(
                act,
                target=args.target,
                delete_branch=getattr(args, "delete_branch", False),
            )
        else:
            parser.error(f"Unknown command: {args.cmd}")
            return 2

        _emit(res, as_json)
        return 0
    except Exception as exc:
        if as_json:
            print(json.dumps({"error": str(exc), "error_type": type(exc).__name__}, ensure_ascii=False))
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
