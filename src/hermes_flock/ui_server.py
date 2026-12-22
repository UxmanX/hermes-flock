"""Standalone zero-dependency HTTP dashboard server for ``hermes-flock``.

Serves the live Web UI (``static/index.html``, ``styles.css``, ``app.js``,
``logo.svg``) over Python's stdlib ``ThreadingHTTPServer``, reading
``LiveTelemetryStore`` (``flock_live.json``) and ``BridgeRegistry``
(``flock_state.json``) strictly read-only, or rendering an interactive built-in
multi-family demo snapshot when ``demo=True``.
"""

from __future__ import annotations

import hashlib
import http.server
import json
import threading
import time
import urllib.parse
import webbrowser
from pathlib import Path
from typing import Any

from .config import default_live_path, default_state_path
from .roles import get_family_label, infer_model_family
from .store import LiveTelemetryStore

DASHBOARD_VERSION = "0.1.0"
STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_RAW_BYTES = 512 * 1024

_STATIC_ALLOWLIST: dict[str, tuple[str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
    "/logo.svg": ("logo.svg", "image/svg+xml"),
}


# ── Helpers ──────────────────────────────────────────────────────────────────


def _token_total(tokens: Any) -> int:
    if not isinstance(tokens, dict):
        return 0
    total = int(tokens.get("total") or 0)
    if total > 0:
        return total
    return int(tokens.get("input") or 0) + int(tokens.get("output") or 0)


def _status_rank(status: str) -> int:
    s = (status or "").lower()
    if s in ("starting", "running"):
        return 0
    if s in ("idle", "completed", "done"):
        return 1
    if s == "standby":
        return 2
    if s == "interrupted_or_recovered":
        return 3
    if s in ("failed", "cancelled", "error"):
        return 4
    return 5


def _normalize_mode(mode: Any) -> str:
    raw = str(mode or "flock").strip().lower().replace("-", "_")
    if raw == "swarm_loop":
        return "flock_loop"
    if raw == "swarm":
        return "flock"
    return raw or "flock"


def _safe_read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
        loaded = json.loads(raw)
        return loaded if isinstance(loaded, dict) else None
    except Exception:
        return None


def compute_snapshot_etag(snapshot: dict[str, Any]) -> str:
    """Compute a deterministic quoted HTTP ETag ignoring volatile timestamps."""
    stable = {
        k: v
        for k, v in snapshot.items()
        if k not in ("generated_at", "etag")
    }
    payload = json.dumps(stable, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
    return f'"{digest}"'


def _etag_matches(if_none_match: str | None, current_etag: str) -> bool:
    if not if_none_match:
        return False
    norm_cur = current_etag.strip().removeprefix("W/").strip('"')
    for part in if_none_match.split(","):
        token = part.strip()
        if token == "*":
            return True
        norm_tok = token.removeprefix("W/").strip('"')
        if norm_tok and norm_tok == norm_cur:
            return True
    return False


# ── Built-In Multi-Family Demo Snapshot ──────────────────────────────────────


def _demo_dataset() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return deterministic, zero-leak multi-family demo runs and workers."""
    base_ts = 1766350000.0

    race_diff = (
        "--- a/src/limiter/bucket.py\n"
        "+++ b/src/limiter/bucket.py\n"
        "@@ -18,12 +18,28 @@ class AsyncTokenBucket:\n"
        "-    async def acquire(self, tokens: float = 1.0) -> None:\n"
        "-        await self._wait(tokens)\n"
        "+    async def acquire(self, tokens: float = 1.0, timeout: float | None = None) -> bool:\n"
        "+        deadline = None if timeout is None else (self._clock() + timeout)\n"
        "+        async with self._cond:\n"
        "+            while True:\n"
        "+                self._refill()\n"
        "+                if self._available >= tokens:\n"
        "+                    self._available -= tokens\n"
        "+                    return True\n"
        "+                wait_s = (tokens - self._available) / self._rate\n"
        "+                if deadline is not None:\n"
        "+                    rem = deadline - self._clock()\n"
        "+                    if rem <= 0:\n"
        "+                        return False\n"
        "+                    wait_s = min(wait_s, rem)\n"
        "+                await asyncio.sleep(wait_s)\n"
    )

    runs: list[dict[str, Any]] = [
        {
            "run_id": "race-rate-limiter",
            "title": "Async Token-Bucket Rate Limiter",
            "mode": "race",
            "preset": "balanced",
            "status": "completed",
            "goal": "Implement a cancellation-safe async token bucket with monotonic clock injection and burst backpressure.",
            "created_at": base_ts,
            "updated_at": base_ts + 24.0,
            "duration_ms": 24100,
            "badge_text": "★ Winner: A",
            "badge_tone": "pass",
            "summary": {
                "winner_label": "Candidate A",
                "winner_model": "claude-opus-4",
                "winner_family": "anthropic",
                "verify_cmd": "pytest -q",
                "base_sha": "7c4e91a",
                "merge_command": "hermes-flock merge racer-a",
                "judge": {
                    "model": "gemini-2.5-pro",
                    "family": "google",
                    "status": "completed",
                    "duration_ms": 4800,
                    "tokens": {"input": 6400, "output": 820, "total": 7220},
                    "verdict": (
                        "**Candidate A (`claude-opus-4`) wins cleanly** with the smallest, most maintainable diff "
                        "(`+142 / -31`) and 24/24 deterministic tests passing in `1.4s`.\n\n"
                        "- **Correctness**: Properly handles `asyncio.CancelledError` without leaking tokens or starving waiters.\n"
                        "- **Comparison**: Candidate B (`gpt-5`) also passed all 24 tests (`+188 / -44`) but introduced a redundant lock wrapper. "
                        "Candidate C (`deepseek-r1`) failed 2 deadline-timeout edge cases."
                    ),
                },
                "candidates": {
                    "Candidate A": {
                        "label": "Candidate A",
                        "worker_name": "racer-a",
                        "model": "claude-opus-4",
                        "family": "anthropic",
                        "worktree_branch": "flock/race-a-claude-opus-4",
                        "diff_additions": 142,
                        "diff_deletions": 31,
                        "duration_ms": 14200,
                        "verify": {"passed": True, "exit_code": 0, "summary": "24 passed", "elapsed_s": 1.4},
                        "diff_preview": race_diff,
                    },
                    "Candidate B": {
                        "label": "Candidate B",
                        "worker_name": "racer-b",
                        "model": "gpt-5",
                        "family": "openai",
                        "worktree_branch": "flock/race-b-gpt-5",
                        "diff_additions": 188,
                        "diff_deletions": 44,
                        "duration_ms": 16800,
                        "verify": {"passed": True, "exit_code": 0, "summary": "24 passed", "elapsed_s": 1.9},
                        "diff_preview": race_diff,
                    },
                    "Candidate C": {
                        "label": "Candidate C",
                        "worker_name": "racer-c",
                        "model": "deepseek-r1",
                        "family": "deepseek",
                        "worktree_branch": "flock/race-c-deepseek-r1",
                        "diff_additions": 96,
                        "diff_deletions": 18,
                        "duration_ms": 18400,
                        "verify": {"passed": False, "exit_code": 1, "summary": "2 failed", "elapsed_s": 2.1},
                    },
                },
            },
            "board": [
                {
                    "seq": 1,
                    "ts": base_ts + 1.0,
                    "kind": "brief",
                    "sender": "coordinator",
                    "to": "@all",
                    "text": "@all 3 isolated git worktrees hydrated from 7c4e91a (.venv symlinked). Target: async token-bucket rate limiter.",
                },
                {
                    "seq": 2,
                    "ts": base_ts + 14.0,
                    "kind": "handoff",
                    "sender": "racer-a",
                    "to": "@judge",
                    "text": "@judge Patch ready on flock/race-a-claude-opus-4 (+142/-31). pytest -q: 24 passed in 1.4s.",
                },
                {
                    "seq": 3,
                    "ts": base_ts + 17.0,
                    "kind": "handoff",
                    "sender": "racer-b",
                    "to": "@judge",
                    "text": "@judge Patch ready on flock/race-b-gpt-5 (+188/-44). pytest -q: 24 passed in 1.9s.",
                },
                {
                    "seq": 4,
                    "ts": base_ts + 19.0,
                    "kind": "failed",
                    "sender": "racer-c",
                    "to": "@judge",
                    "text": "@judge Verification failed on flock/race-c-deepseek-r1 (exit=1: 2 deadline tests failed).",
                },
                {
                    "seq": 5,
                    "ts": base_ts + 24.0,
                    "kind": "verdict",
                    "sender": "judge",
                    "to": "@coordinator",
                    "text": "@coordinator [done] Crown awarded to @racer-a (Candidate A · claude-opus-4). Run `hermes-flock merge racer-a` to land.",
                },
            ],
        },
        {
            "run_id": "council-cache-invalidation",
            "title": "Event-Driven Cache Invalidation",
            "mode": "council",
            "preset": "balanced",
            "status": "completed",
            "goal": "Design a multi-region cache invalidation strategy balancing p99 read latency, consistency, and failover blast radius.",
            "created_at": base_ts - 420.0,
            "updated_at": base_ts - 392.0,
            "duration_ms": 27600,
            "badge_text": "3 Families",
            "badge_tone": "run",
            "summary": {
                "winner": "Proposal A",
                "ranking": ["Proposal A", "Proposal B", "Proposal C"],
                "judge": {
                    "model": "grok-3",
                    "family": "xai",
                    "status": "completed",
                    "duration_ms": 5400,
                    "tokens": {"input": 9100, "output": 1340, "total": 10440},
                    "verdict_and_synthesis": (
                        "### Blind Ranking: Proposal A > Proposal B > Proposal C\n"
                        "- **Consensus**: All 3 independent families converged on lease-tokenized writes paired with short jittered TTLs.\n"
                        "- **Key Differentiator**: Proposal A (`claude-opus-4`) paired monotonic version vectors with bounded invalidation queues, avoiding thundering-herd storms.\n"
                        "- **Synthesized Plan**: Adopt Proposal A's versioned invalidation bus + Proposal B's (`gpt-5`) regional circuit breaker + Proposal C's (`deepseek-r1`) stale-while-revalidate fallback."
                    ),
                },
                "anonymized_map": {
                    "Proposal A": {
                        "model": "claude-opus-4",
                        "family": "anthropic",
                        "status": "completed",
                        "duration_ms": 11200,
                        "tokens": {"input": 3100, "output": 1480, "total": 4580},
                        "response": "Use monotonic entity version tokens over a partitioned invalidation stream with bounded consumer lag and local L1 lease guards.",
                    },
                    "Proposal B": {
                        "model": "gpt-5",
                        "family": "openai",
                        "status": "completed",
                        "duration_ms": 12800,
                        "tokens": {"input": 3100, "output": 1620, "total": 4720},
                        "response": "Combine regional Redis Streams fan-out with per-key jittered TTLs and automatic read-through circuit breakers on broker partition.",
                    },
                    "Proposal C": {
                        "model": "deepseek-r1",
                        "family": "deepseek",
                        "status": "completed",
                        "duration_ms": 15900,
                        "tokens": {"input": 3100, "output": 1890, "total": 4990},
                        "response": "Apply write-behind invalidation tombstones with probabilistic early expiration (XFetch) and stale-while-revalidate bounds.",
                    },
                },
            },
            "board": [
                {
                    "seq": 1,
                    "ts": base_ts - 420.0,
                    "kind": "brief",
                    "sender": "coordinator",
                    "to": "@all",
                    "text": "@all Parallel cross-family proposals requested (Anthropic, OpenAI, DeepSeek). Names will be stripped before judging.",
                },
                {
                    "seq": 2,
                    "ts": base_ts - 404.0,
                    "kind": "handoff",
                    "sender": "anonymizer",
                    "to": "@redteam-judge",
                    "text": "@redteam-judge Shuffled blind bundle ready: Proposal A, Proposal B, Proposal C (0 provider hints leaked).",
                },
                {
                    "seq": 3,
                    "ts": base_ts - 392.0,
                    "kind": "done",
                    "sender": "redteam-judge",
                    "to": "@coordinator",
                    "text": "@coordinator [done] Ranking finalized: A > B > C. Identity map revealed post-verdict.",
                },
            ],
        },
        {
            "run_id": "bv-oauth-pkce",
            "title": "OAuth 2.1 PKCE Token Rotation",
            "mode": "build_verify",
            "preset": "cross-family",
            "status": "completed",
            "goal": "Add strict S256 PKCE verifier validation and refresh-token reuse detection with cross-family audit.",
            "created_at": base_ts - 900.0,
            "updated_at": base_ts - 855.0,
            "duration_ms": 45200,
            "badge_text": "PASS · 2 rounds",
            "badge_tone": "pass",
            "summary": {
                "verdict": "PASS",
                "verifier_model": "gpt-5",
                "verifier_family": "openai",
                "builder": {
                    "model": "claude-opus-4",
                    "family": "anthropic",
                    "last_response": (
                        "Implemented constant-time S256 PKCE digest verification (`hmac.compare_digest`), "
                        "atomic refresh-token family revocation on replay detection, and 16 regression tests."
                    ),
                },
                "rounds": [
                    {
                        "round": 1,
                        "verifier": {
                            "model": "gpt-5",
                            "family": "openai",
                            "verdict": "FAIL",
                            "audit": (
                                "- **MAJOR**: `verify_pkce()` compared base64url digests with `==` instead of `hmac.compare_digest`.\n"
                                "- **MINOR**: Missing explicit test for rotated refresh-token replay revoking the full token family.\n"
                                "- **VERDICT: FAIL** — returning findings to Builder via `--resume`."
                            ),
                        },
                    },
                    {
                        "round": 2,
                        "verifier": {
                            "model": "gpt-5",
                            "family": "openai",
                            "verdict": "PASS",
                            "audit": (
                                "- Confirmed `hmac.compare_digest` in `auth/pkce.py` and full replay-revocation test coverage.\n"
                                "- `pytest -q tests/test_pkce.py`: 16 passed, 0 failed.\n"
                                "- **VERDICT: PASS**"
                            ),
                        },
                    },
                ],
            },
            "board": [
                {
                    "seq": 1,
                    "ts": base_ts - 900.0,
                    "kind": "brief",
                    "sender": "coordinator",
                    "to": "@builder",
                    "text": "@builder Implement OAuth 2.1 PKCE S256 verification and refresh token rotation.",
                },
                {
                    "seq": 2,
                    "ts": base_ts - 878.0,
                    "kind": "failed",
                    "sender": "auditor",
                    "to": "@builder",
                    "text": "@builder Round 1 FAIL: 1 MAJOR timing-comparison finding. Resuming builder session to patch.",
                },
                {
                    "seq": 3,
                    "ts": base_ts - 855.0,
                    "kind": "done",
                    "sender": "auditor",
                    "to": "@coordinator",
                    "text": "@coordinator [done] Round 2 VERDICT: PASS (cross-family Anthropic → OpenAI gate cleared).",
                },
            ],
        },
        {
            "run_id": "loop-release-audit",
            "title": "Release Hardening & Security Audit",
            "mode": "flock_loop",
            "preset": "peer-swarm",
            "status": "completed",
            "goal": "Coordinate planner, builder, verifier, and on-demand standby security reviewer via shared #seq board.",
            "created_at": base_ts - 1400.0,
            "updated_at": base_ts - 1362.0,
            "duration_ms": 38400,
            "badge_text": "3 rounds",
            "badge_tone": "pass",
            "roster": [
                {"name": "planner", "model": "gemini-2.5-pro", "family": "google", "standby": False},
                {"name": "builder", "model": "claude-opus-4", "family": "anthropic", "standby": False},
                {"name": "verifier", "model": "deepseek-r1", "family": "deepseek", "standby": False},
                {"name": "security", "model": "grok-3", "family": "xai", "standby": True},
            ],
            "summary": {
                "stop_reason": "completed",
                "rounds_executed": 3,
                "goal": "Harden release artifact checksums, verify CSP headers, and confirm zero secret leaks before tagging v0.1.0.",
            },
            "board": [
                {
                    "seq": 1,
                    "ts": base_ts - 1400.0,
                    "kind": "handoff",
                    "sender": "planner",
                    "to": "@builder",
                    "text": "@builder Checklist locked: SHA-256 checksums, CSP frame-src lock, and wheel static asset manifest.",
                },
                {
                    "seq": 2,
                    "ts": base_ts - 1388.0,
                    "kind": "wake",
                    "sender": "builder",
                    "to": "@security",
                    "text": "@security Waking standby specialist to audit CSP policy and ETag cache headers.",
                },
                {
                    "seq": 3,
                    "ts": base_ts - 1374.0,
                    "kind": "handoff",
                    "sender": "security",
                    "to": "@verifier",
                    "text": "@verifier CSP headers and static path allowlist approved with zero traversal paths.",
                },
                {
                    "seq": 4,
                    "ts": base_ts - 1362.0,
                    "kind": "done",
                    "sender": "verifier",
                    "to": "@coordinator",
                    "text": "@coordinator [done] All release gates verified (18/18 tests passing, 0 leaks).",
                },
            ],
        },
    ]

    workers: list[dict[str, Any]] = [
        {
            "worker_id": "w-racer-a",
            "run_id": "race-rate-limiter",
            "name": "racer-a",
            "role": "builder",
            "profile": "default",
            "model": "claude-opus-4",
            "family": "anthropic",
            "family_label": "Anthropic",
            "status": "idle",
            "current_activity": "Winner ★ · pytest 24 passed (+142/-31)",
            "live_text": "",
            "session_id": "sess-demo-claude-01",
            "cwd": "/worktrees/race-a-claude-opus-4",
            "worktree_path": "/worktrees/race-a-claude-opus-4",
            "worktree_branch": "flock/race-a-claude-opus-4",
            "turn_count": 1,
            "created_at": base_ts + 0.5,
            "updated_at": base_ts + 14.7,
            "duration_ms": 14200,
            "tokens": {"input": 7800, "output": 2840, "total": 10640},
            "token_total": 10640,
            "last_error": None,
            "last_response": "Implemented cancellation-safe `AsyncTokenBucket.acquire()` with deadline bounds and 24 passing unit tests.",
            "recent_events": [
                {"type": "tool_use", "name": "edit_file", "input_preview": "src/limiter/bucket.py"},
                {"type": "tool_result", "name": "edit_file", "is_error": False, "duration_ms": 18},
                {"type": "tool_use", "name": "run_command", "input_preview": "pytest -q"},
                {"type": "tool_result", "name": "run_command", "is_error": False, "duration_ms": 1410},
            ],
        },
        {
            "worker_id": "w-racer-b",
            "run_id": "race-rate-limiter",
            "name": "racer-b",
            "role": "builder",
            "profile": "default",
            "model": "gpt-5",
            "family": "openai",
            "family_label": "OpenAI",
            "status": "idle",
            "current_activity": "Completed · pytest 24 passed (+188/-44)",
            "live_text": "",
            "session_id": "sess-demo-gpt5-02",
            "cwd": "/worktrees/race-b-gpt-5",
            "worktree_path": "/worktrees/race-b-gpt-5",
            "worktree_branch": "flock/race-b-gpt-5",
            "turn_count": 1,
            "created_at": base_ts + 0.5,
            "updated_at": base_ts + 17.3,
            "duration_ms": 16800,
            "tokens": {"input": 8100, "output": 3210, "total": 11310},
            "token_total": 11310,
            "last_error": None,
            "last_response": "Implemented token bucket with dedicated waiter deque and lock wrapper; all 24 tests passed.",
            "recent_events": [
                {"type": "tool_use", "name": "edit_file", "input_preview": "src/limiter/bucket.py"},
                {"type": "tool_result", "name": "run_command", "is_error": False, "duration_ms": 1890},
            ],
        },
        {
            "worker_id": "w-racer-c",
            "run_id": "race-rate-limiter",
            "name": "racer-c",
            "role": "reasoner",
            "profile": "default",
            "model": "deepseek-r1",
            "family": "deepseek",
            "family_label": "DeepSeek",
            "status": "failed",
            "current_activity": "Verify FAIL · 2 deadline tests failed",
            "live_text": "",
            "session_id": "sess-demo-deepseek-03",
            "cwd": "/worktrees/race-c-deepseek-r1",
            "worktree_path": "/worktrees/race-c-deepseek-r1",
            "worktree_branch": "flock/race-c-deepseek-r1",
            "turn_count": 1,
            "created_at": base_ts + 0.5,
            "updated_at": base_ts + 18.9,
            "duration_ms": 18400,
            "tokens": {"input": 7400, "output": 4120, "total": 11520},
            "token_total": 11520,
            "last_error": "pytest exited with code 1 (2 failed: test_zero_timeout, test_cancelled_waiter)",
            "last_response": "Patched token refill loop; 22/24 tests passed.",
            "recent_events": [
                {"type": "tool_use", "name": "run_command", "input_preview": "pytest -q"},
                {"type": "tool_result", "name": "run_command", "is_error": True, "duration_ms": 2120},
            ],
        },
        {
            "worker_id": "w-race-judge",
            "run_id": "race-rate-limiter",
            "name": "diff-judge",
            "role": "verifier",
            "profile": "default",
            "model": "gemini-2.5-pro",
            "family": "google",
            "family_label": "Google",
            "status": "idle",
            "current_activity": "Verdict published · Crowned Candidate A",
            "live_text": "",
            "session_id": "sess-demo-gemini-04",
            "cwd": "/workspace/rate-limiter",
            "worktree_path": None,
            "worktree_branch": None,
            "turn_count": 1,
            "created_at": base_ts + 19.2,
            "updated_at": base_ts + 24.0,
            "duration_ms": 4800,
            "tokens": {"input": 6400, "output": 820, "total": 7220},
            "token_total": 7220,
            "last_error": None,
            "last_response": "Awarded race winner to Candidate A (`claude-opus-4`) based on clean cancellation semantics and minimal diff footprint.",
            "recent_events": [
                {"type": "tool_result", "name": "judge_diffs", "is_error": False, "duration_ms": 4800},
            ],
        },
        {
            "worker_id": "w-council-judge",
            "run_id": "council-cache-invalidation",
            "name": "redteam-judge",
            "role": "redteam",
            "profile": "default",
            "model": "grok-3",
            "family": "xai",
            "family_label": "xAI",
            "status": "idle",
            "current_activity": "Blind Council judged · A > B > C",
            "live_text": "",
            "session_id": "sess-demo-grok-05",
            "cwd": "/workspace/rate-limiter",
            "worktree_path": None,
            "worktree_branch": None,
            "turn_count": 1,
            "created_at": base_ts - 398.0,
            "updated_at": base_ts - 392.0,
            "duration_ms": 5400,
            "tokens": {"input": 9100, "output": 1340, "total": 10440},
            "token_total": 10440,
            "last_error": None,
            "last_response": "Synthesized blind proposals A, B, and C into a unified versioned cache invalidation architecture.",
            "recent_events": [
                {"type": "tool_result", "name": "synthesize_council", "is_error": False, "duration_ms": 5400},
            ],
        },
    ]

    return runs, workers


def _build_sibling_highlights(
    runs: list[dict[str, Any]],
    selected_run: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    if not selected_run:
        return []
    highlights: list[dict[str, Any]] = []
    sel_id = selected_run.get("run_id")
    # Prefer a council sibling when viewing a race (or vice-versa)
    preferred = [
        r for r in runs
        if r.get("run_id") != sel_id and _normalize_mode(r.get("mode")) == "council"
    ]
    others = [r for r in runs if r.get("run_id") != sel_id and r not in preferred]
    for cand in (preferred + others)[:1]:
        summ = cand.get("summary") or {}
        mode = _normalize_mode(cand.get("mode"))
        item: dict[str, Any] = {
            "run_id": cand.get("run_id"),
            "title": cand.get("title"),
            "mode": mode,
            "blind_reveals": [],
            "judge_model": None,
            "judge_family": "other",
            "excerpt": "",
        }
        if mode == "council":
            anon = summ.get("anonymized_map") or summ.get("model_map") or {}
            for label, info in anon.items():
                if isinstance(info, dict):
                    fam = info.get("family") or infer_model_family(info.get("model"))
                    item["blind_reveals"].append(
                        {"label": label, "model": info.get("model") or "?", "family": fam}
                    )
            j = summ.get("judge") or {}
            item["judge_model"] = j.get("model")
            item["judge_family"] = j.get("family") or infer_model_family(j.get("model"))
            ranking = summ.get("ranking") or []
            rank_str = " > ".join(str(x) for x in ranking) if ranking else ""
            item["excerpt"] = (
                f"Blind ranking {rank_str}. Consensus on lease-tokenized versioned invalidation with jittered TTLs and circuit-breaker fallback."
                if rank_str
                else str(j.get("verdict_and_synthesis") or cand.get("goal") or "")[:200]
            )
        else:
            item["excerpt"] = str(cand.get("goal") or "")[:200]
        highlights.append(item)
    return highlights


def build_demo_snapshot(selected_run_id: str | None = None) -> dict[str, Any]:
    """Return a rich, deterministic, zero-leak multi-family demo dashboard snapshot."""
    runs, workers = _demo_dataset()
    focus_id = selected_run_id or runs[0]["run_id"]
    selected_run: dict[str, Any] | None = None

    if focus_id == "__standalone__":
        selected_run = None
    elif focus_id == "__all__":
        selected_run = runs[0]
    else:
        selected_run = next((r for r in runs if r["run_id"] == focus_id), runs[0])

    if focus_id == "__standalone__":
        view_workers = [w for w in workers if not w.get("run_id")]
    elif focus_id == "__all__" or not selected_run:
        view_workers = workers
    else:
        # Include run workers plus the cross-family council judge so all 5 families stay visible
        run_workers = [w for w in workers if w.get("run_id") == selected_run["run_id"]]
        if selected_run["run_id"] == "race-rate-limiter":
            extra = [w for w in workers if w["worker_id"] == "w-council-judge"]
            view_workers = run_workers + extra
        else:
            view_workers = run_workers or workers

    families = sorted({str(w.get("family") or "other") for w in workers})
    total_tokens = sum(int(w.get("token_total") or 0) for w in workers)
    running = sum(1 for w in workers if w.get("status") in ("starting", "running"))
    idle = sum(1 for w in workers if w.get("status") in ("idle", "completed"))
    failed = sum(1 for w in workers if w.get("status") in ("failed", "cancelled"))

    run_headers = [
        {
            "run_id": r["run_id"],
            "title": r["title"],
            "mode": r["mode"],
            "preset": r.get("preset"),
            "status": r.get("status", "completed"),
            "created_at": r.get("created_at"),
            "updated_at": r.get("updated_at"),
            "duration_ms": r.get("duration_ms"),
            "board_count": len(r.get("board") or []),
            "running_count": 0,
            "badge_text": r.get("badge_text"),
            "badge_tone": r.get("badge_tone"),
        }
        for r in runs
    ]

    snap: dict[str, Any] = {
        "version": DASHBOARD_VERSION,
        "mode": "demo",
        "demo": True,
        "has_live_data": False,
        "generated_at": time.time(),
        "telemetry_path": "built-in://demo",
        "kpis": {
            "running": running,
            "idle": idle,
            "failed": failed,
            "total_workers": len(workers),
            "total_tokens": total_tokens,
            "run_count": len(runs),
            "families": families,
        },
        "focus_run_id": focus_id,
        "runs": run_headers,
        "selected_run": selected_run,
        "sibling_highlights": _build_sibling_highlights(runs, selected_run),
        "workers": view_workers,
        "raw_meta": {
            "telemetry_path": "built-in://demo",
            "state_path": "built-in://demo",
            "bytes": 0,
            "exists": True,
        },
    }
    snap["etag"] = compute_snapshot_etag(snap)
    return snap


# ── Live Telemetry Projection ────────────────────────────────────────────────


def _normalize_worker(
    raw: dict[str, Any],
    live_entry: dict[str, Any] | None = None,
    *,
    cap_response: int = 3000,
    cap_events: int = 20,
) -> dict[str, Any]:
    wid = str(raw.get("worker_id") or "")
    status = str(raw.get("status") or (live_entry.get("status") if live_entry else "") or "unknown")
    is_running = status in ("starting", "running")

    live = live_entry if isinstance(live_entry, dict) else None
    live_matches = bool(
        live
        and (
            not raw.get("run_id")
            or not live.get("turn_run_id")
            or str(live.get("turn_run_id")) == str(raw.get("run_id"))
        )
    )

    model_display = str(
        raw.get("resolved_model")
        or raw.get("model")
        or raw.get("requested_model")
        or (live.get("resolved_model") if live else None)
        or (live.get("model") if live else None)
        or "default"
    )
    family = str(
        raw.get("family")
        or (live.get("family") if live else None)
        or infer_model_family(model_display)
    ).lower()
    fam_label = str(
        raw.get("family_label")
        or (live.get("family_label") if live else None)
        or get_family_label(family)
    )

    full_resp = str(
        raw.get("last_response")
        or (live.get("last_response") if live else "")
        or ""
    )
    resp_truncated = cap_response > 0 and len(full_resp) > cap_response

    events_src = (
        live.get("recent_events")
        if (is_running and live_matches and live and isinstance(live.get("recent_events"), list))
        else raw.get("recent_events")
    )
    if not isinstance(events_src, list):
        events_src = (live.get("recent_events") if live and isinstance(live.get("recent_events"), list) else [])

    tokens = raw.get("tokens") or (live.get("tokens") if live else None) or {}
    return {
        "worker_id": wid,
        "run_id": raw.get("swarm_id") or raw.get("orchestration_run_id") or (live.get("swarm_id") if live else None) or raw.get("run_id"),
        "turn_run_id": raw.get("turn_run_id") or raw.get("run_id"),
        "name": str(raw.get("name") or (live.get("name") if live else None) or wid),
        "role": raw.get("role") or (live.get("role") if live else None),
        "profile": str(raw.get("profile") or (live.get("profile") if live else None) or "default"),
        "model": model_display,
        "family": family,
        "family_label": fam_label,
        "status": status,
        "current_activity": str(
            (live.get("current_activity") if is_running and live_matches and live else None)
            or raw.get("current_activity")
            or status
        ),
        "live_text": str(live.get("live_text") or "") if (is_running and live_matches and live) else "",
        "session_id": raw.get("session_id") or (live.get("session_id") if live else None),
        "cwd": raw.get("worktree_path") or raw.get("cwd") or (live.get("worktree_path") if live else None),
        "worktree_path": raw.get("worktree_path") or (live.get("worktree_path") if live else None),
        "worktree_branch": raw.get("worktree_branch") or (live.get("worktree_branch") if live else None),
        "turn_count": int(raw.get("turn_count") or (live.get("turn_count") if live else 0) or 0),
        "created_at": raw.get("created_at") or (live.get("turn_started_at") if live else None),
        "updated_at": raw.get("updated_at") or (live.get("updated_at") if live else None),
        "turn_started_at": raw.get("turn_started_at") or (live.get("turn_started_at") if live else None),
        "finished_at": raw.get("finished_at") or (live.get("finished_at") if live else None),
        "duration_ms": raw.get("duration_ms") if raw.get("duration_ms") is not None else (live.get("duration_ms") if live else None),
        "tokens": tokens,
        "token_total": _token_total(tokens),
        "last_error": raw.get("last_error") or (live.get("last_error") if live else None),
        "last_response": (
            f"{full_resp[:cap_response]}\n... [truncated — click worker to load full output]"
            if resp_truncated
            else full_resp
        ),
        "response_truncated": resp_truncated,
        "response_chars": len(full_resp),
        "recent_events": events_src[-cap_events:] if cap_events > 0 else events_src,
    }


def _enrich_run_summary(run: dict[str, Any]) -> dict[str, Any]:
    """Ensure ``summary`` reflects ``diffs`` and ``verdict`` from ``LiveTelemetryStore``."""
    summary = dict(run.get("summary") or {}) if isinstance(run.get("summary"), dict) else {}
    mode = _normalize_mode(run.get("mode"))
    verdict = run.get("verdict")
    diffs = run.get("diffs")

    if mode == "race":
        if isinstance(diffs, dict) and diffs and "candidates" not in summary:
            summary["candidates"] = diffs
        if isinstance(verdict, dict):
            summary.setdefault("winner_label", verdict.get("winner_label") or verdict.get("winner"))
            summary.setdefault("winner_model", verdict.get("winner_model"))
            summary.setdefault("winner_family", verdict.get("winner_family"))
            summary.setdefault("merge_command", verdict.get("merge_command"))
            if "judge" not in summary:
                summary["judge"] = verdict.get("judge") or {
                    "model": verdict.get("judge_model") or verdict.get("model"),
                    "family": verdict.get("judge_family") or verdict.get("family"),
                    "status": verdict.get("status") or "completed",
                    "verdict": verdict.get("summary") or verdict.get("verdict") or "",
                }
    elif mode == "council":
        if isinstance(verdict, dict):
            summary.setdefault("winner", verdict.get("winner") or verdict.get("winner_label"))
            summary.setdefault("ranking", verdict.get("ranking"))
            if "judge" not in summary:
                summary["judge"] = verdict.get("judge") or {
                    "model": verdict.get("judge_model") or verdict.get("model"),
                    "family": verdict.get("judge_family") or verdict.get("family"),
                    "status": verdict.get("status") or "completed",
                    "verdict_and_synthesis": verdict.get("summary") or verdict.get("synthesized_plan") or "",
                }
            if "anonymized_map" not in summary and isinstance(verdict.get("model_map"), dict):
                summary["anonymized_map"] = verdict["model_map"]
    elif mode == "build_verify":
        if isinstance(verdict, dict):
            summary.setdefault("verdict", verdict.get("verdict") or verdict.get("status"))
            summary.setdefault("verifier_model", verdict.get("judge_model") or verdict.get("verifier_model"))
            summary.setdefault("verifier_family", verdict.get("judge_family") or verdict.get("verifier_family"))
            summary.setdefault("rounds", verdict.get("rounds"))

    # Normalize family fields on judge / candidates / anonymized_map
    if isinstance(summary.get("judge"), dict):
        j = dict(summary["judge"])
        if j.get("model") and not j.get("family"):
            j["family"] = infer_model_family(j.get("model"))
        summary["judge"] = j

    if isinstance(summary.get("candidates"), dict):
        norm_cands: dict[str, Any] = {}
        for k, v in summary["candidates"].items():
            if isinstance(v, dict):
                c = dict(v)
                if c.get("model") and not c.get("family"):
                    c["family"] = infer_model_family(c.get("model"))
                if "worktree_branch" not in c and c.get("branch"):
                    c["worktree_branch"] = c["branch"]
                if "diff_additions" not in c and c.get("insertions") is not None:
                    c["diff_additions"] = int(c["insertions"] or 0)
                if "diff_deletions" not in c and c.get("deletions") is not None:
                    c["diff_deletions"] = int(c["deletions"] or 0)
                norm_cands[k] = c
            else:
                norm_cands[k] = v
        summary["candidates"] = norm_cands

    if isinstance(summary.get("anonymized_map"), dict):
        norm_map: dict[str, Any] = {}
        for k, v in summary["anonymized_map"].items():
            if isinstance(v, dict):
                p = dict(v)
                if p.get("model") and not p.get("family"):
                    p["family"] = infer_model_family(p.get("model"))
                norm_map[k] = p
            else:
                norm_map[k] = v
        summary["anonymized_map"] = norm_map

    return summary


def _run_badge(run: dict[str, Any], running_count: int) -> tuple[str | None, str]:
    if running_count > 0 or run.get("status") == "running":
        return "LIVE", "run"
    mode = _normalize_mode(run.get("mode"))
    summ = run.get("summary") or {}
    if mode == "race":
        w = summ.get("winner_label") or summ.get("winner")
        return (f"★ {w}", "pass") if w else ("No winner", "warn")
    if mode == "council":
        n = len(summ.get("anonymized_map") or summ.get("model_map") or {})
        return (f"{n} Families", "run") if n else ("Council", "neutral")
    if mode == "build_verify":
        v = str(summ.get("verdict") or run.get("status") or "").upper()
        return (v, "pass" if v == "PASS" else ("fail" if v == "FAIL" else "neutral"))
    if mode == "flock_loop":
        rnds = summ.get("rounds_executed")
        return (f"{rnds} rounds", "pass") if rnds is not None else (str(run.get("status") or "done"), "neutral")
    return str(run.get("status") or "done"), "neutral"


def build_live_snapshot(
    telemetry_path: Path | str | None = None,
    *,
    state_path: Path | str | None = None,
    selected_run_id: str | None = None,
) -> dict[str, Any]:
    """Read ``LiveTelemetryStore`` and sibling ``BridgeRegistry`` into a normalized snapshot."""
    s_path = Path(state_path).expanduser() if state_path is not None else default_state_path()
    l_path = (
        Path(telemetry_path).expanduser()
        if telemetry_path is not None
        else default_live_path(s_path if state_path is not None else None)
    )

    store = LiveTelemetryStore(live_path=l_path)
    live_doc = store.read_snapshot()
    state_doc = _safe_read_json(s_path) or {"version": 1, "workers": {}, "swarms": {}}

    # Merge workers from registry + live store (excluding deleted)
    live_workers = live_doc.get("workers") if isinstance(live_doc.get("workers"), dict) else {}
    state_workers = state_doc.get("workers") if isinstance(state_doc.get("workers"), dict) else {}

    merged_workers: list[dict[str, Any]] = []
    seen_wids: set[str] = set()
    for wid, raw in state_workers.items():
        if not isinstance(raw, dict) or raw.get("status") == "deleted":
            continue
        seen_wids.add(str(wid))
        merged_workers.append(_normalize_worker(raw, live_workers.get(wid)))
    for wid, live_w in live_workers.items():
        if str(wid) in seen_wids or not isinstance(live_w, dict):
            continue
        if live_w.get("status") == "deleted":
            continue
        merged_workers.append(_normalize_worker(live_w, live_w))

    merged_workers.sort(
        key=lambda w: (_status_rank(w["status"]), -float(w.get("created_at") or 0.0))
    )

    running_by_run: dict[str, int] = {}
    running = idle = failed = total_tokens = 0
    for w in merged_workers:
        st = w["status"]
        if st in ("starting", "running"):
            running += 1
            if w.get("run_id"):
                rid = str(w["run_id"])
                running_by_run[rid] = running_by_run.get(rid, 0) + 1
        elif st in ("idle", "completed"):
            idle += 1
        elif st in ("failed", "cancelled", "error"):
            failed += 1
        total_tokens += int(w.get("token_total") or 0)

    # Merge runs from LiveTelemetryStore + swarms from BridgeRegistry
    live_runs = live_doc.get("runs") if isinstance(live_doc.get("runs"), dict) else {}
    state_swarms = state_doc.get("swarms") if isinstance(state_doc.get("swarms"), dict) else {}

    combined_runs: dict[str, dict[str, Any]] = {}
    for sid, sw in state_swarms.items():
        if not isinstance(sw, dict):
            continue
        rid = str(sw.get("swarm_id") or sid)
        combined_runs[rid] = {
            "run_id": rid,
            "title": sw.get("title") or rid,
            "mode": _normalize_mode(sw.get("mode")),
            "preset": sw.get("preset"),
            "status": sw.get("status") or "active",
            "goal": sw.get("goal") or "",
            "created_at": sw.get("created_at"),
            "updated_at": sw.get("updated_at"),
            "duration_ms": sw.get("duration_ms"),
            "roster": sw.get("roster") if isinstance(sw.get("roster"), list) else [],
            "board": sw.get("board") if isinstance(sw.get("board"), list) else [],
            "summary": sw.get("summary"),
            "diffs": sw.get("diffs"),
            "verdict": sw.get("verdict"),
        }

    for rid, lr in live_runs.items():
        if not isinstance(lr, dict):
            continue
        key = str(lr.get("run_id") or rid)
        base = dict(combined_runs.get(key) or {})
        base.update(
            {
                "run_id": key,
                "title": lr.get("title") or base.get("title") or key,
                "mode": _normalize_mode(lr.get("mode") or base.get("mode")),
                "preset": lr.get("preset") if lr.get("preset") is not None else base.get("preset"),
                "status": lr.get("status") or base.get("status") or "running",
                "goal": lr.get("goal") or base.get("goal") or "",
                "created_at": lr.get("created_at") or base.get("created_at"),
                "updated_at": lr.get("updated_at") or base.get("updated_at"),
                "duration_ms": (
                    int(float(lr["elapsed_s"]) * 1000)
                    if lr.get("elapsed_s") is not None
                    else (lr.get("timings", {}).get("total_ms") if isinstance(lr.get("timings"), dict) else base.get("duration_ms"))
                ),
                "roster": lr.get("roster") or base.get("roster") or [],
                "board": lr.get("board") if lr.get("board") else (base.get("board") or []),
                "summary": lr.get("summary") if lr.get("summary") is not None else base.get("summary"),
                "diffs": lr.get("diffs") if lr.get("diffs") is not None else base.get("diffs"),
                "verdict": lr.get("verdict") if lr.get("verdict") is not None else base.get("verdict"),
            }
        )
        combined_runs[key] = base

    norm_runs: list[dict[str, Any]] = []
    for run in combined_runs.values():
        run["summary"] = _enrich_run_summary(run)
        r_count = running_by_run.get(run["run_id"], 0)
        if r_count > 0:
            run["status"] = "running"
        badge_text, badge_tone = _run_badge(run, r_count)
        run["badge_text"] = badge_text
        run["badge_tone"] = badge_tone
        norm_runs.append(run)

    norm_runs.sort(key=lambda r: float(r.get("updated_at") or r.get("created_at") or 0.0), reverse=True)

    run_headers = [
        {
            "run_id": r["run_id"],
            "title": r["title"],
            "mode": r["mode"],
            "preset": r.get("preset"),
            "status": r.get("status"),
            "created_at": r.get("created_at"),
            "updated_at": r.get("updated_at"),
            "duration_ms": r.get("duration_ms"),
            "board_count": len(r.get("board") or []),
            "running_count": running_by_run.get(r["run_id"], 0),
            "badge_text": r.get("badge_text"),
            "badge_tone": r.get("badge_tone"),
        }
        for r in norm_runs
    ]

    active_default = live_doc.get("active_run_id") or (norm_runs[0]["run_id"] if norm_runs else "__all__")
    focus_id = selected_run_id or str(active_default)

    selected_run: dict[str, Any] | None = None
    if focus_id == "__standalone__":
        selected_run = None
    elif focus_id == "__all__":
        selected_run = norm_runs[0] if norm_runs else None
    else:
        selected_run = next((r for r in norm_runs if r["run_id"] == focus_id), None)
        if selected_run is None and norm_runs:
            selected_run = norm_runs[0]

    if focus_id == "__standalone__":
        view_workers = [w for w in merged_workers if not w.get("run_id")]
    elif focus_id == "__all__" or not selected_run:
        view_workers = merged_workers
    else:
        matched = [w for w in merged_workers if w.get("run_id") == selected_run["run_id"]]
        view_workers = matched or merged_workers

    families = sorted({str(w.get("family") or "other") for w in merged_workers})
    has_live_data = bool(norm_runs or merged_workers)
    live_bytes = l_path.stat().st_size if l_path.exists() else 0

    snap: dict[str, Any] = {
        "version": DASHBOARD_VERSION,
        "mode": "live",
        "demo": False,
        "has_live_data": has_live_data,
        "generated_at": time.time(),
        "telemetry_path": str(l_path),
        "kpis": {
            "running": running,
            "idle": idle,
            "failed": failed,
            "total_workers": len(merged_workers),
            "total_tokens": total_tokens,
            "run_count": len(norm_runs),
            "families": families,
        },
        "focus_run_id": focus_id,
        "runs": run_headers,
        "selected_run": selected_run,
        "sibling_highlights": _build_sibling_highlights(norm_runs, selected_run),
        "workers": view_workers,
        "raw_meta": {
            "telemetry_path": str(l_path),
            "state_path": str(s_path),
            "bytes": live_bytes,
            "exists": l_path.exists(),
        },
    }
    snap["etag"] = compute_snapshot_etag(snap)
    return snap


def build_worker_detail(
    worker_id: str,
    *,
    telemetry_path: Path | str | None = None,
    state_path: Path | str | None = None,
    demo: bool = False,
) -> dict[str, Any] | None:
    """Return full, non-truncated worker details for ``/api/worker?id=...``."""
    wid = (worker_id or "").strip()
    if not wid:
        return None
    if demo:
        _, demo_workers = _demo_dataset()
        return next((w for w in demo_workers if w["worker_id"] == wid), None)

    s_path = Path(state_path).expanduser() if state_path is not None else default_state_path()
    l_path = (
        Path(telemetry_path).expanduser()
        if telemetry_path is not None
        else default_live_path(s_path if state_path is not None else None)
    )
    live_doc = LiveTelemetryStore(live_path=l_path).read_snapshot()
    state_doc = _safe_read_json(s_path) or {}
    live_workers = live_doc.get("workers") if isinstance(live_doc.get("workers"), dict) else {}
    state_workers = state_doc.get("workers") if isinstance(state_doc.get("workers"), dict) else {}

    raw = state_workers.get(wid) or live_workers.get(wid)
    if not isinstance(raw, dict):
        return None
    detail = _normalize_worker(raw, live_workers.get(wid), cap_response=0, cap_events=0)
    detail["last_prompt_preview"] = raw.get("last_prompt_preview", "")
    detail["stderr_tail"] = raw.get("stderr_tail", "")
    return detail


# ── Pure-Stdlib ThreadingHTTPServer ──────────────────────────────────────────


class FlockUIServer(http.server.ThreadingHTTPServer):
    """Multi-threaded local HTTP server hosting the Hermes Flock Web Dashboard."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        telemetry_path: Path | str | None = None,
        state_path: Path | str | None = None,
        demo: bool = False,
        static_dir: Path | None = None,
    ) -> None:
        self.state_path = Path(state_path).expanduser() if state_path is not None else default_state_path()
        self.telemetry_path = (
            Path(telemetry_path).expanduser()
            if telemetry_path is not None
            else default_live_path(self.state_path if state_path is not None else None)
        )
        self.demo = bool(demo)
        self.static_dir = Path(static_dir) if static_dir is not None else STATIC_DIR
        super().__init__(server_address, _FlockUIHandler)

    @property
    def bound_port(self) -> int:
        return int(self.server_address[1])

    @property
    def url(self) -> str:
        host = str(self.server_address[0] or "127.0.0.1")
        if host == "0.0.0.0":
            host = "127.0.0.1"
        return f"http://{host}:{self.bound_port}"


class _FlockUIHandler(http.server.BaseHTTPRequestHandler):
    server: FlockUIServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep local CLI stdout/stderr clean unless debugged explicitly
        return

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        *,
        content_type: str,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        if body:
            self.wfile.write(body)

    def _send_json(
        self,
        status: int,
        payload: dict[str, Any],
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(
            status,
            raw,
            content_type="application/json; charset=utf-8",
            extra_headers=extra_headers,
        )

    def _parse_demo_flag(self, qs: dict[str, list[str]]) -> bool:
        if "demo" not in qs:
            return self.server.demo
        raw = (qs["demo"][0] or "").strip().lower()
        return raw in ("1", "true", "yes", "on")

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlsplit(self.path)
        route = parsed.path or "/"
        qs = urllib.parse.parse_qs(parsed.query)

        # Static assets (strict allowlist prevents traversal)
        if route in _STATIC_ALLOWLIST:
            fname, ctype = _STATIC_ALLOWLIST[route]
            asset = self.server.static_dir / fname
            if not asset.is_file():
                self._send_json(404, {"ok": False, "error": f"Static asset missing: {fname}"})
                return
            self._send_bytes(200, asset.read_bytes(), content_type=ctype)
            return

        if route == "/api/health":
            use_demo = self._parse_demo_flag(qs)
            live_exists = self.server.telemetry_path.exists()
            self._send_json(
                200,
                {
                    "ok": True,
                    "version": DASHBOARD_VERSION,
                    "mode": "demo" if use_demo else "live",
                    "telemetry_path": str(self.server.telemetry_path),
                    "has_live_data": live_exists,
                },
            )
            return

        if route in ("/api/snapshot", "/api/state"):
            use_demo = self._parse_demo_flag(qs)
            run_id = (qs.get("run_id") or qs.get("swarmId") or [None])[0]
            snap = (
                build_demo_snapshot(selected_run_id=run_id)
                if use_demo
                else build_live_snapshot(
                    telemetry_path=self.server.telemetry_path,
                    state_path=self.server.state_path,
                    selected_run_id=run_id,
                )
            )
            etag = str(snap.get("etag") or compute_snapshot_etag(snap))
            if _etag_matches(self.headers.get("If-None-Match"), etag):
                self.send_response(304)
                self.send_header("ETag", etag)
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                return
            self._send_json(200, snap, extra_headers={"ETag": etag})
            return

        if route == "/api/worker":
            wid = (qs.get("id") or [""])[0]
            use_demo = self._parse_demo_flag(qs)
            detail = build_worker_detail(
                wid,
                telemetry_path=self.server.telemetry_path,
                state_path=self.server.state_path,
                demo=use_demo,
            )
            if detail is None:
                self._send_json(404, {"worker": None, "error": "Worker not found"})
                return
            self._send_json(200, {"worker": detail})
            return

        if route == "/api/raw":
            kind = (qs.get("kind") or ["telemetry"])[0].strip().lower()
            use_demo = self._parse_demo_flag(qs)
            if use_demo:
                snap = build_demo_snapshot()
                txt = json.dumps(snap, indent=2, ensure_ascii=False)
                self._send_json(
                    200,
                    {
                        "kind": kind,
                        "path": "built-in://demo",
                        "exists": True,
                        "size": len(txt.encode("utf-8")),
                        "truncated": False,
                        "text": txt,
                    },
                )
                return
            target = self.server.state_path if kind in ("registry", "state") else self.server.telemetry_path
            if not target.exists():
                self._send_json(
                    200,
                    {
                        "kind": kind,
                        "path": str(target),
                        "exists": False,
                        "size": 0,
                        "truncated": False,
                        "text": "",
                    },
                )
                return
            raw_text = target.read_text(encoding="utf-8", errors="replace")
            truncated = len(raw_text) > MAX_RAW_BYTES
            self._send_json(
                200,
                {
                    "kind": kind,
                    "path": str(target),
                    "exists": True,
                    "size": target.stat().st_size,
                    "truncated": truncated,
                    "text": (
                        raw_text[:MAX_RAW_BYTES] + "\n... [truncated]"
                        if truncated
                        else raw_text
                    ),
                },
            )
            return

        self._send_json(404, {"ok": False, "error": f"Not found: {route}"})


def create_ui_server(
    telemetry_path: Path | str | None = None,
    *,
    state_path: Path | str | None = None,
    host: str = "127.0.0.1",
    port: int = 0,
    demo: bool = False,
) -> FlockUIServer:
    """Create and bind a ``FlockUIServer`` without entering ``serve_forever()``."""
    return FlockUIServer(
        (host, int(port)),
        telemetry_path=telemetry_path,
        state_path=state_path,
        demo=demo,
    )


def serve_ui(
    telemetry_path: Path | str | None = None,
    host: str = "127.0.0.1",
    port: int = 0,
    demo: bool = False,
    open_browser: bool = True,
    *,
    state_path: Path | str | None = None,
    blocking: bool = True,
) -> FlockUIServer:
    """Start the standalone local Hermes Flock Web Dashboard server.

    When ``blocking=True`` (default for CLI), serves until ``KeyboardInterrupt``
    and closes cleanly. When ``blocking=False``, runs in a daemon thread and
    returns the bound :class:`FlockUIServer` instance immediately.
    """
    server = create_ui_server(
        telemetry_path=telemetry_path,
        state_path=state_path,
        host=host,
        port=port,
        demo=demo,
    )
    url = server.url
    if open_browser:
        threading.Timer(0.15, lambda: webbrowser.open(url)).start()

    if not blocking:
        thread = threading.Thread(target=server.serve_forever, daemon=True, name="hermes-flock-ui")
        thread.start()
        return server

    mode_label = "demo preview" if demo else f"live ({server.telemetry_path})"
    print(f"Hermes Flock Dashboard running at {url} [{mode_label}] (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
    return server


__all__ = [
    "DASHBOARD_VERSION",
    "STATIC_DIR",
    "FlockUIServer",
    "build_demo_snapshot",
    "build_live_snapshot",
    "build_worker_detail",
    "compute_snapshot_etag",
    "create_ui_server",
    "serve_ui",
]
