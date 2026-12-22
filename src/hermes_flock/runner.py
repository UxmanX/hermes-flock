"""Cross-platform JIT Hermes CLI worker runner, MockBackend, and lifecycle manager."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from .catalog import (
    get_active_profile,
    list_all_models,
    list_profiles,
    resolve_profile_and_model,
)
from .config import (
    FlockConfig,
    find_hermes_exe,
    hidden_subprocess_kwargs,
    is_mock_env_enabled,
    load_config,
)
from .roles import (
    check_modality_compatibility,
    check_prompt_budget,
    get_family_label,
    infer_model_family,
    resolve_role,
    validate_reasoning_effort,
)
from .store import (
    BridgeRegistry,
    LiveTelemetryStore,
    find_session_across_profiles,
    is_pid_alive,
    query_hermes_sessions,
    read_hermes_session,
)
from .worktree import (
    MergeResult,
    create_worktree,
    inspect_worktree,
    merge_worktree_branch,
    remove_worktree,
)

VALID_CHAT_SOURCES = frozenset({"cli", "tool", "oneshot"})
_STDERR_SID_RE = re.compile(
    r"(?:^|\b)(?:Session|session_id)\s*:\s*([A-Za-z0-9][A-Za-z0-9._-]{4,})(?=\s|$)"
)
_SID_STOPWORDS = frozenset(
    {"failed", "error", "missing", "locked", "active", "timeout", "closed", "denied"}
)
_TEXT_PREVIEW_CAP = 500


if sys.platform == "win32":
    _R_K32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _R_K32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    _R_K32.OpenProcess.restype = ctypes.c_void_p
    _R_K32.QueryFullProcessImageNameW.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_wchar_p,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    _R_K32.QueryFullProcessImageNameW.restype = ctypes.c_int
    _R_K32.CloseHandle.argtypes = [ctypes.c_void_p]
    _R_K32.CloseHandle.restype = ctypes.c_int


def _is_hermes_pid(pid: int | None) -> bool:
    """Return True if *pid* is an active Hermes process (prevents PID-reuse collateral kills)."""
    if not pid or int(pid) <= 0:
        return False
    p = int(pid)
    if sys.platform == "win32":
        process_query_limited = 0x1000
        h = _R_K32.OpenProcess(process_query_limited, False, p)
        if not h:
            return False
        try:
            buf = ctypes.create_unicode_buffer(1024)
            size = ctypes.c_uint32(1024)
            if not _R_K32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
                return False
            img = buf.value.lower()
            return "hermes" in Path(img).name or "hermes" in img
        finally:
            _R_K32.CloseHandle(h)
    return is_pid_alive(p)


def _kill_process_tree(pid: int | None) -> bool:
    """Terminate a process tree cleanly (Windows ``taskkill /T /F``; POSIX ``os.killpg``)."""
    if not pid or int(pid) <= 0:
        return False
    p = int(pid)
    if sys.platform == "win32":
        try:
            res = subprocess.run(
                ["taskkill", "/PID", str(p), "/T", "/F"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
                **hidden_subprocess_kwargs(),
            )
            return res.returncode == 0 or not is_pid_alive(p)
        except Exception:
            return not is_pid_alive(p)

    # POSIX: terminate process group first, fall back to direct PID and SIGKILL
    try:
        pgid = os.getpgid(p)
        os.killpg(pgid, signal.SIGTERM)
    except OSError:
        try:
            os.kill(p, signal.SIGTERM)
        except OSError:
            return not is_pid_alive(p)

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if not is_pid_alive(p):
            return True
        time.sleep(0.05)

    try:
        pgid = os.getpgid(p)
        os.killpg(pgid, signal.SIGKILL)
    except OSError:
        try:
            os.kill(p, signal.SIGKILL)
        except OSError:
            pass
    return not is_pid_alive(p)


def parse_stream_json_line(line: str) -> dict[str, Any] | None:
    """Parse one stdout line from ``hermes chat --format stream-json``."""
    raw = (line or "").strip()
    if not raw or not raw.startswith("{"):
        return None
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def parse_session_id_from_stderr(line: str) -> str | None:
    """Extract a Hermes session ID from a stderr line (``Session: <id>``)."""
    m = _STDERR_SID_RE.search(line or "")
    if not m:
        return None
    cand = m.group(1).strip()
    if cand.lower() in _SID_STOPWORDS:
        return None
    return cand


def _build_profile_prefix(profile: str, hermes_exe: str) -> list[str]:
    p = (profile or "").strip()
    if p and p.lower() != "auto":
        return [hermes_exe, "-p", p]
    return [hermes_exe]


def build_chat_argv(
    *,
    hermes_exe: str,
    profile: str,
    session_id: str | None = None,
    cwd: str | None = None,
    source: str = "tool",
    title: str | None = None,
    model: str | None = None,
    provider: str | None = None,
    reasoning: str | None = None,
    toolsets: list[str] | str | None = None,
    skills: list[str] | str | None = None,
    max_turns: int | None = None,
    yolo: bool = True,
    accept_hooks: bool = True,
    checkpoints: bool = False,
) -> list[str]:
    """Construct safe ``hermes chat --format stream-json`` argv for creation or resume.

    Enforces Hermes CLI policy invariants:
    - Resume mode passes ONLY ``--resume <session_id>`` (never creation-only flags).
    - Creation mode never passes gateway-incompatible flags.
    - Prompts are always supplied via stdin (``--query-file -``).
    """
    prefix = _build_profile_prefix(profile, hermes_exe)
    base = [
        *prefix,
        "chat",
        "--query-file",
        "-",
        "--oneshot",
        "--format",
        "stream-json",
        "--quiet",
    ]

    if session_id:
        return [*base, "--resume", session_id]

    src = (source or "tool").strip()
    if src not in VALID_CHAT_SOURCES:
        raise ValueError(
            f"Invalid Hermes chat --source {source!r}; must be one of {sorted(VALID_CHAT_SOURCES)}."
        )

    argv = [*base, "--source", src]
    if cwd:
        argv.extend(["--in", str(cwd)])
    if title:
        argv.extend(["-c", title, "--create-if-missing"])
    if model:
        argv.extend(["-m", model])
    if provider:
        argv.extend(["--provider", provider])
    if reasoning:
        argv.extend(["--reasoning", reasoning])

    if toolsets:
        ts_val = (
            ",".join(str(t).strip() for t in toolsets if str(t).strip())
            if isinstance(toolsets, (list, tuple))
            else str(toolsets).strip()
        )
        if ts_val:
            argv.extend(["-t", ts_val])

    if skills:
        sk_val = (
            ",".join(str(s).strip() for s in skills if str(s).strip())
            if isinstance(skills, (list, tuple))
            else str(skills).strip()
        )
        if sk_val:
            argv.extend(["-s", sk_val])

    if max_turns is not None:
        argv.extend(["--max-turns", str(int(max_turns))])
    if yolo:
        argv.append("--yolo")
    if accept_hooks:
        argv.append("--accept-hooks")
    if checkpoints:
        argv.append("--checkpoints")

    return argv


def _truncate(text: Any, cap: int = _TEXT_PREVIEW_CAP) -> str:
    s = str(text or "")
    return s if len(s) <= cap else s[:cap] + "..."


# ── Deterministic Mock Backend (Zero-API End-to-End Execution) ───────────────


class MockBackend:
    """Deterministic local simulation backend for zero-API demos, CI, and testing.

    Produces distinct cross-family engineering proposals, real isolated file edits
    inside git worktrees for code races, structured adversarial verifier verdicts,
    and multi-round peer-to-peer ``@mention`` handoffs.
    """

    _FAMILY_STYLES: dict[str, tuple[str, str]] = {
        "anthropic": (
            "Safety-First Modular Architecture",
            "Emphasizes strict invariants, explicit error boundaries, and zero-side-effect interfaces.",
        ),
        "openai": (
            "Pragmatic Interface-Driven Implementation",
            "Prioritizes clean ergonomic APIs, deterministic state transitions, and crisp testability.",
        ),
        "deepseek": (
            "Formal Invariant & Algorithmic Rigor",
            "Targets O(1)/O(log N) complexity guarantees, lock-free edge safety, and formal proofs.",
        ),
        "google": (
            "Scalable Observability-First Design",
            "Optimizes for throughput, structured telemetry, and graceful horizontal scaling.",
        ),
        "xai": (
            "Low-Latency Direct Execution",
            "Eliminates indirection overhead with minimal allocations and tight failure budgets.",
        ),
        "meta": (
            "Open-Weights Reproducible Blueprint",
            "Focuses on portable standard-library primitives and transparent behavior.",
        ),
        "mistral": (
            "Compact High-Efficiency Pattern",
            "Keeps modules lean with clear contracts and fast startup latency.",
        ),
        "qwen": (
            "Structured Verification-Oriented Pattern",
            "Combines concise data models with comprehensive boundary assertions.",
        ),
        "local": (
            "Offline-First Local Execution Strategy",
            "Operates with zero external dependencies and deterministic local I/O.",
        ),
    }

    @staticmethod
    def _slug(val: str) -> str:
        cleaned = re.sub(r"[^a-z0-9_]+", "_", (val or "worker").lower()).strip("_")
        return (cleaned[:28] or "worker")

    @classmethod
    def _write_worktree_solution(
        cls,
        *,
        cwd: str,
        worker_name: str,
        model: str,
        family: str,
        prompt: str,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Create and stage a real, clean Python module inside an isolated git worktree."""
        wt_path = Path(cwd)
        slug = cls._slug(f"{worker_name}_{family}")
        rel_name = f"flock_candidate_{slug}.py"
        file_path = wt_path / rel_name
        style_title, style_desc = cls._FAMILY_STYLES.get(
            family, ("Balanced Engineering Strategy", "Clean deterministic implementation.")
        )
        task_digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:10]
        func_name = f"solve_{slug}"
        code = (
            f'"""Deterministic mock candidate generated by {model} ({family})."""\n\n'
            "from __future__ import annotations\n\n"
            "from dataclasses import dataclass\n\n\n"
            "@dataclass(frozen=True)\n"
            "class CandidateResult:\n"
            '    """Structured output for verification and benchmark inspection."""\n\n'
            "    strategy: str\n"
            "    model: str\n"
            "    family: str\n"
            "    task_digest: str\n"
            "    ok: bool = True\n\n\n"
            f"def {func_name}(payload: dict[str, object] | None = None) -> CandidateResult:\n"
            f'    """{style_title}: {style_desc}"""\n'
            "    _ = payload or {}\n"
            "    return CandidateResult(\n"
            f'        strategy="{style_title}",\n'
            f'        model="{model}",\n'
            f'        family="{family}",\n'
            f'        task_digest="{task_digest}",\n'
            "        ok=True,\n"
            "    )\n"
        )
        file_path.write_text(code, encoding="utf-8")

        # Stage the new file so `git diff <base_sha>` captures full unified diff & numstat
        subprocess.run(
            ["git", "add", rel_name],
            cwd=str(wt_path),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            **hidden_subprocess_kwargs(),
        )

        now = time.time()
        events = [
            {
                "type": "tool_use",
                "name": "write_file",
                "input_preview": json.dumps({"path": rel_name, "bytes": len(code)}),
                "ts": now,
            },
            {
                "type": "tool_result",
                "name": "write_file",
                "is_error": False,
                "duration_ms": 14,
                "output_preview": f"Wrote and staged {rel_name} ({len(code.splitlines())} lines).",
                "ts": now + 0.01,
            },
        ]
        summary = (
            f"Implemented `{rel_name}` using **{style_title}** ({model} / {family}).\n"
            f"- Added typed `CandidateResult` and `{func_name}()`.\n"
            f"- Staged clean diff ready for deterministic verification and review."
        )
        return summary, events

    @classmethod
    def _handle_council_judge(cls, prompt: str, model: str, family: str) -> str:
        labels = re.findall(r"###\s+(Proposal\s+[A-Z])\b", prompt)
        if not labels:
            labels = ["Proposal A", "Proposal B"]
        winner = labels[0]
        ranking_lines = [
            f"{idx}. **{lbl}** — Strong architectural clarity, edge-case coverage, and maintainability."
            if idx == 1
            else f"{idx}. **{lbl}** — Solid baseline design with minor gaps in failure recovery."
            for idx, lbl in enumerate(labels, 1)
        ]
        flaw_lines = [
            f"- **{lbl}**: Clarify timeout budgets and idempotency boundaries under concurrent load."
            for lbl in labels
        ]
        return (
            f"WINNER: {winner}\n\n"
            "## Flaws & Blind Spots\n"
            + "\n".join(flaw_lines)
            + "\n\n## Ranking\n"
            + "\n".join(ranking_lines)
            + "\n\n## Consensus\n"
            "- All proposals agree on explicit interface contracts, isolated state transitions, and automated tests.\n\n"
            "## Disagreements\n"
            "- Trade-offs between upfront abstraction layers versus lean single-module execution paths.\n\n"
            "## Risks\n"
            "- Concurrent writes and partial failure cleanup must remain strictly atomic.\n\n"
            "## Hybrid Synthesis\n"
            f"Adopt {winner}'s modular architecture while incorporating explicit concurrency fencing, "
            f"deterministic verification gates, and zero-side-effect rollback semantics (judged by {model}/{family})."
        )

    @classmethod
    def _handle_race_judge(cls, prompt: str, model: str, family: str) -> str:
        blocks = re.split(r"(?=###\s+Candidate\s+[A-Z]\b)", prompt)
        candidates: list[tuple[str, bool, int]] = []
        for blk in blocks:
            m = re.match(r"###\s+(Candidate\s+[A-Z])\b", blk)
            if not m:
                continue
            label = m.group(1)
            failed_verify = "passed=False" in blk or "status: failed" in blk.lower()
            passed_verify = "passed=True" in blk and not failed_verify
            diff_bonus = 1 if ("+++" in blk or "flock_candidate_" in blk) else 0
            candidates.append((label, passed_verify or not failed_verify, diff_bonus))

        if not candidates:
            candidates = [("Candidate A", True, 1)]

        # Prefer passing candidates with non-empty diffs
        ranked = sorted(candidates, key=lambda item: (not item[1], -item[2], item[0]))
        winner = ranked[0][0] if any(c[1] for c in ranked) else "NONE"

        scorecard = [
            f"{idx}. **{lbl}** — verify={'PASS' if ok else 'FAIL'}, patch={'present' if d else 'minimal'}"
            for idx, (lbl, ok, d) in enumerate(ranked, 1)
        ]
        return (
            f"WINNER: {winner}\n\n"
            "## Ranked Scorecard\n"
            + "\n".join(scorecard)
            + "\n\n## Concrete Flaws\n"
            "- Ensure any candidate failing deterministic verification is disqualified before merge.\n"
            "- Confirm edge-case input validation and docstrings across all touched modules.\n\n"
            "## Merge Recommendations\n"
            f"Merge {winner} cleanly into the target branch after final smoke checks (judged by {model}/{family})."
        )

    @classmethod
    def _handle_verifier(cls, prompt: str, model: str, family: str) -> str:
        verify_failed = "passed=False" in prompt
        round1_forced_fail = "MOCK_FAIL_ROUND_1" in prompt and "Round 1" in prompt

        if verify_failed:
            return (
                "VERDICT: FAIL\n\n"
                "- [BLOCKER] Deterministic verification command exited non-zero; fix failing tests before merge.\n"
                "- [MAJOR] Re-run full verification suite after patching the defect."
            )
        if round1_forced_fail:
            return (
                "VERDICT: FAIL\n\n"
                "- [MAJOR] Missing defensive boundary check detected in Round 1 adversarial audit.\n"
                "- [MINOR] Add explicit return-type documentation for edge conditions."
            )
        return (
            "VERDICT: PASS\n\n"
            f"Cross-family adversarial review ({model} / {family}) found zero blockers.\n"
            "- [MINOR] Consider adding extra property-based tests for extreme input sizes."
        )

    @classmethod
    def _handle_flock_loop(
        cls,
        prompt: str,
        worker_name: str,
        model: str,
        family: str,
        turn_count: int,
    ) -> str:
        # Subsequent turn (--resume) completes cleanly
        if turn_count > 0 or "New swarm board updates addressed to @" in prompt:
            return (
                f"@coordinator [done] @{worker_name} ({model}/{family}) processed peer updates "
                "and finalized all assigned deliverables."
            )

        roster_line = ""
        for line in prompt.splitlines():
            if line.strip().startswith("Roster:"):
                roster_line = line
                break

        # Parse roster entries like `@builder (gpt-5), @reviewer (deepseek-r1 [standby])`
        entries: list[tuple[str, bool]] = []
        for m in re.finditer(r"@([a-zA-Z0-9_-]+)\s*\(([^)]*)\)", roster_line):
            rname = m.group(1).strip().lower()
            is_standby = "[standby]" in m.group(2).lower()
            entries.append((rname, is_standby))

        self_low = worker_name.strip().lower()
        self_entry = next((e for e in entries if e[0] == self_low), (self_low, False))
        is_self_standby = self_entry[1]

        # If a standby specialist was woken up, verify and mark done
        if is_self_standby:
            return (
                f"@coordinator [done] Standby specialist @{worker_name} ({model}/{family}) "
                "completed review and confirmed all invariants hold."
            )

        # If standby specialists exist, hand off to the first standby peer
        standby_peers = [name for name, st in entries if st and name != self_low]
        if standby_peers:
            target = standby_peers[0]
            return (
                f"@{target} Completed primary deliverable as @{worker_name} ({model}/{family}). "
                "Please review edge cases, validate assumptions, and report final readiness."
            )

        # Otherwise if there is a next peer in roster and we are earlier in the list, hand off once
        non_standby = [name for name, _ in entries]
        if self_low in non_standby:
            idx = non_standby.index(self_low)
            if idx == 0 and len(non_standby) > 1:
                nxt = non_standby[1]
                return (
                    f"@{nxt} Completed initial stage as @{worker_name} ({model}/{family}). "
                    "Handing off blueprint and constraints for your stage."
                )

        return (
            f"@coordinator [done] @{worker_name} ({model}/{family}) completed its assigned slice cleanly."
        )

    @classmethod
    def _handle_council_proposal(cls, prompt: str, model: str, family: str) -> str:
        style_title, style_desc = cls._FAMILY_STYLES.get(
            family, ("Structured Engineering Proposal", "Clean maintainable implementation.")
        )
        first_line = prompt.strip().splitlines()[0][:140]
        return (
            f"## Proposed Solution\n"
            f"Apply **{style_title}** ({model} / {family}) for: {first_line}\n"
            f"{style_desc}\n\n"
            "## Implementation Steps\n"
            "1. Define explicit data contracts and validation boundaries.\n"
            "2. Implement core logic with atomic state transitions and clear error paths.\n"
            "3. Verify behavior via deterministic unit and integration checks.\n\n"
            "## Key Assumptions\n"
            "- Inputs are well-typed and operations may execute concurrently across workers.\n\n"
            "## Risks & Edge Cases\n"
            "- Partial failures, timeouts, and concurrent access must leave repository state consistent."
        )

    @classmethod
    def execute(
        cls,
        *,
        worker_name: str,
        model: str,
        family: str,
        prompt: str,
        cwd: str,
        worktree: bool,
        turn_count: int,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Simulate one complete Hermes turn deterministically without external API calls."""
        t0 = time.time()
        sid = session_id or f"mock-{uuid.uuid4().hex[:12]}"
        events: list[dict[str, Any]] = [
            {"type": "init", "model": model, "session_id": sid, "ts": t0}
        ]

        if "ANONYMIZED PROPOSALS:" in prompt or "### Proposal A" in prompt:
            text = cls._handle_council_judge(prompt, model, family)
        elif "CANDIDATES:" in prompt and "WINNER: Candidate" in prompt:
            text = cls._handle_race_judge(prompt, model, family)
        elif "VERDICT: PASS" in prompt and "VERDICT: FAIL" in prompt:
            text = cls._handle_verifier(prompt, model, family)
        elif "<swarm_board_protocol>" in prompt or "New swarm board updates addressed to @" in prompt:
            text = cls._handle_flock_loop(prompt, worker_name, model, family, turn_count)
        elif worktree and Path(cwd).is_dir() and (Path(cwd) / ".git").exists():
            text, edit_events = cls._write_worktree_solution(
                cwd=cwd,
                worker_name=worker_name,
                model=model,
                family=family,
                prompt=prompt,
            )
            events.extend(edit_events)
        elif "## Proposed Solution" in prompt:
            text = cls._handle_council_proposal(prompt, model, family)
        elif "Scout the repository" in prompt or "without modifying files" in prompt:
            files = sorted(
                p.name for p in Path(cwd).iterdir() if not p.name.startswith(".")
            )[:12] if Path(cwd).is_dir() else []
            text = (
                f"Scout summary ({model} / {family}):\n"
                f"- Workspace root: `{cwd}`\n"
                f"- Top-level entries: {', '.join(files) or '(empty)'}\n"
                "- Recommended approach: keep changes minimal, typed, and covered by tests."
            )
        else:
            style_title, _ = cls._FAMILY_STYLES.get(family, ("Direct Solution", ""))
            text = (
                f"[{model} | {family}] Completed task using {style_title}.\n"
                f"Summary: Processed prompt ({len(prompt)} chars) on turn {turn_count + 1}."
            )

        in_tok = max(32, len(prompt) // 4)
        out_tok = max(24, len(text) // 4)
        duration_ms = max(18, int((time.time() - t0) * 1000) + 25)
        return {
            "session_id": sid,
            "resolved_model": model,
            "text": text,
            "events": events,
            "tokens": {"input": in_tok, "output": out_tok, "total": in_tok + out_tok},
            "duration_ms": duration_ms,
            "exit_code": 0,
            "error": None,
        }


# ── Cross-Platform JIT FlockRunner ───────────────────────────────────────────


class FlockRunner:
    """Zero-daemon JIT multi-agent runner and lifecycle manager for Hermes Agent."""

    def __init__(
        self,
        *,
        config: FlockConfig | None = None,
        backend: str | None = None,
        state_path: Path | None = None,
        live_path: Path | None = None,
        local_home: Path | None = None,
        roaming_dir: Path | None = None,
        worktree_base: Path | None = None,
        hermes_exe: str | None = None,
        reconcile: bool = True,
    ) -> None:
        self.config = config or load_config()
        resolved_backend = (
            backend.strip().lower()
            if backend and str(backend).strip()
            else ("mock" if is_mock_env_enabled() else self.config.backend.strip().lower())
        )
        if resolved_backend not in ("hermes", "mock"):
            raise ValueError(f"Unknown backend {resolved_backend!r}; expected 'hermes' or 'mock'.")
        self.backend = resolved_backend

        self._local_home = local_home or (
            Path(self.config.hermes_home).expanduser() if self.config.hermes_home else None
        )
        self._roaming_dir = roaming_dir
        effective_state_path = state_path or (
            Path(self.config.state_dir).expanduser() / "flock_state.json"
            if self.config.state_dir
            else None
        )
        self.registry = BridgeRegistry(state_path=effective_state_path)
        self.live_store = LiveTelemetryStore(live_path=live_path, state_path=self.registry.path)
        self._worktree_base = worktree_base or self.config.resolved_worktree_dir(self.registry.path)
        self._hermes_exe_override = hermes_exe or self.config.hermes_exe

        if reconcile:
            self.registry.reconcile_stale_runs(local_home=self._local_home)

        self._cond = threading.Condition()
        self._procs: dict[str, subprocess.Popen[str]] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._live: dict[str, dict[str, Any]] = {}

    @property
    def is_mock(self) -> bool:
        return self.backend == "mock"

    def _hermes_exe(self) -> str:
        return find_hermes_exe(self._hermes_exe_override)

    def discover_catalog(
        self,
        *,
        profile: str | None = None,
        include_cached: bool = False,
        search: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Discover sanitized Hermes profiles and models (safe even if Hermes is absent)."""
        try:
            return list_all_models(
                profile=profile,
                include_cached=include_cached,
                search=search,
                limit=limit,
                local_home=self._local_home,
                roaming_dir=self._roaming_dir,
            )
        except (ValueError, FileNotFoundError):
            return {
                "active_profile": "default",
                "profile_count": 0,
                "profiles": [],
                "all_models": [],
            }

    def list_models(
        self,
        *,
        profile: str | None = None,
        include_cached: bool = False,
        search: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Alias for ``discover_catalog``."""
        return self.discover_catalog(
            profile=profile,
            include_cached=include_cached,
            search=search,
            limit=limit,
        )

    def _run_hermes_cli(
        self,
        args: list[str],
        *,
        profile: str | None = None,
        timeout: int = 30,
    ) -> subprocess.CompletedProcess[str]:
        exe = self._hermes_exe()
        cmd = [*_build_profile_prefix(profile or "", exe), *args]
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            **hidden_subprocess_kwargs(),
        )

    def _resolve_cwd(self, cwd: str | None) -> str:
        if cwd and str(cwd).strip():
            p = Path(str(cwd).strip()).expanduser().resolve()
            if not p.is_dir():
                raise ValueError(f"Working directory does not exist: {p}")
            return str(p)
        try:
            cur = Path.cwd().resolve()
            if cur.is_dir():
                return str(cur)
        except OSError:
            pass
        return str(Path.home().resolve())

    def _set_live(
        self,
        worker_id: str,
        *,
        publish: bool = False,
        force: bool = False,
        **fields: Any,
    ) -> None:
        with self._cond:
            buf = self._live.setdefault(
                worker_id,
                {
                    "live_text": "",
                    "current_activity": "starting",
                    "recent_events": [],
                    "stderr_tail": "",
                    "cancel_requested": False,
                },
            )
            buf.update(fields)
            snap = dict(buf) if publish else None
        if snap is not None:
            self.live_store.publish(worker_id, snap, force=force)

    def _get_live_copy(self, worker_id: str) -> dict[str, Any]:
        with self._cond:
            buf = self._live.get(worker_id)
            if not buf:
                return {}
            return {
                "live_text": buf.get("live_text", ""),
                "current_activity": buf.get("current_activity", ""),
                "recent_events": list(buf.get("recent_events") or []),
                "stderr_tail": buf.get("stderr_tail", ""),
                "cancel_requested": bool(buf.get("cancel_requested", False)),
            }

    def _publish_worker_snapshot(self, worker: dict[str, Any], *, force: bool = True) -> None:
        model_display = worker.get("resolved_model") or worker.get("requested_model") or "default"
        family = worker.get("family") or infer_model_family(
            model_display, provider=worker.get("provider")
        )
        self.live_store.publish(
            worker["worker_id"],
            {
                "orchestration_run_id": worker.get("swarm_id"),
                "turn_run_id": worker.get("run_id"),
                "swarm_id": worker.get("swarm_id"),
                "bridge_pid": worker.get("bridge_pid"),
                "name": worker.get("name"),
                "role": worker.get("role"),
                "model": model_display,
                "resolved_model": worker.get("resolved_model"),
                "family": family,
                "family_label": get_family_label(family),
                "profile": worker.get("profile") or "default",
                "status": worker.get("status") or "idle",
                "current_activity": worker.get("current_activity") or worker.get("status") or "idle",
                "live_text": "",
                "last_response": worker.get("last_response") or "",
                "last_error": worker.get("last_error"),
                "recent_events": worker.get("recent_events") or [],
                "session_id": worker.get("session_id"),
                "worktree_path": worker.get("worktree_path"),
                "worktree_branch": worker.get("worktree_branch"),
                "tokens": worker.get("tokens") or {},
                "duration_ms": worker.get("duration_ms"),
                "turn_count": worker.get("turn_count") or 0,
                "turn_started_at": worker.get("turn_started_at"),
                "finished_at": worker.get("finished_at"),
            },
            force=force,
        )

    def _worker_view(
        self,
        worker: dict[str, Any],
        *,
        include_events: bool = True,
        include_response: bool = True,
        live_all: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        out = dict(worker)
        wid = worker["worker_id"]
        live = self._get_live_copy(wid)
        is_running = worker.get("status") in ("starting", "running")
        if is_running and not live:
            source = live_all if live_all is not None else self.live_store.read_all()
            live = dict(source.get(wid) or {})
        if is_running and live:
            out["current_activity"] = live.get("current_activity") or worker.get("current_activity")
            out["live_text"] = live.get("live_text", "")
            if include_events:
                out["recent_events"] = live.get("recent_events", [])
            if live.get("stderr_tail"):
                out["stderr_tail"] = live["stderr_tail"]
        else:
            if not include_events:
                out.pop("recent_events", None)
        if not include_response:
            out.pop("last_response", None)
            out.pop("live_text", None)
        return out

    # ── Turn Execution (Mock & Live Hermes) ──────────────────────────────

    def _execute_mock_turn(
        self,
        worker_id: str,
        prompt: str,
        cwd: str,
        *,
        run_id: str | None = None,
        post_board_done: bool = True,
        ephemeral: bool = False,
    ) -> None:
        cur_rec = self.registry.get_worker(worker_id) or {}
        if run_id is None:
            run_id = cur_rec.get("run_id")

        def _is_fenced_owner() -> bool:
            if not run_id:
                return True
            cur = self.registry.get_worker(worker_id)
            return bool(cur) and (not cur.get("run_id") or cur.get("run_id") == run_id)

        model = cur_rec.get("requested_model") or "gpt-5"
        family = cur_rec.get("family") or infer_model_family(model, provider=cur_rec.get("provider"))
        w_name = str(cur_rec.get("name") or worker_id)
        turn_count = int(cur_rec.get("turn_count") or 0)

        if _is_fenced_owner():
            self.registry.update_worker(
                worker_id,
                status="running",
                pid=None,
                bridge_pid=os.getpid(),
                current_activity="thinking",
            )
            self._set_live(
                worker_id,
                publish=True,
                force=True,
                turn_run_id=run_id,
                orchestration_run_id=cur_rec.get("swarm_id"),
                swarm_id=cur_rec.get("swarm_id"),
                name=w_name,
                role=cur_rec.get("role"),
                model=model,
                family=family,
                family_label=get_family_label(family),
                profile=cur_rec.get("profile") or "default",
                bridge_pid=os.getpid(),
                status="running",
                current_activity="thinking",
                turn_started_at=time.time(),
            )

        try:
            res = MockBackend.execute(
                worker_name=w_name,
                model=model,
                family=family,
                prompt=prompt,
                cwd=cwd,
                worktree=bool(cur_rec.get("worktree", False)),
                turn_count=turn_count,
                session_id=cur_rec.get("session_id"),
            )
            status = "idle" if res["exit_code"] == 0 else "failed"
            err_msg = res.get("error")
        except Exception as exc:
            res = {
                "session_id": cur_rec.get("session_id") or f"mock-{uuid.uuid4().hex[:12]}",
                "resolved_model": model,
                "text": "",
                "events": [],
                "tokens": {},
                "duration_ms": 1,
                "exit_code": 1,
            }
            status = "failed"
            err_msg = str(exc)

        updated: dict[str, Any] | None = None
        if _is_fenced_owner():
            updated = self.registry.update_worker(
                worker_id,
                status=status,
                pid=None,
                bridge_pid=None,
                cancel_requested=False,
                session_id=res["session_id"],
                resolved_model=res["resolved_model"],
                last_response=res["text"],
                last_error=err_msg,
                exit_code=res["exit_code"],
                tokens=res["tokens"],
                duration_ms=res["duration_ms"],
                current_activity=status,
                recent_events=res["events"][-50:],
                finished_at=time.time(),
                turn_count=turn_count + 1,
            )
            if updated is not None:
                self._publish_worker_snapshot(updated, force=True)

        swarm_id = (updated or cur_rec).get("swarm_id")
        if post_board_done and swarm_id and _is_fenced_owner():
            preview = _truncate(res["text"] or err_msg or "(no output)", 600)
            entry = self.registry.post_board(
                swarm_id,
                sender=w_name,
                to="coordinator",
                kind="done" if status == "idle" else status,
                text=preview,
                worker_id=worker_id,
                session_id=res["session_id"],
            )
            if entry:
                self.live_store.append_board_message(swarm_id, entry)

        if ephemeral and _is_fenced_owner():
            try:
                self.delete_workers_with_retry([worker_id], cleanup_worktree=False)
            except Exception:
                pass

        with self._cond:
            self._threads.pop(worker_id, None)
            self._live.pop(worker_id, None)
            self._cond.notify_all()

    def _execute_turn(
        self,
        worker_id: str,
        prompt: str,
        argv: list[str],
        cwd: str,
        timeout_seconds: float | None,
        *,
        run_id: str | None = None,
        post_board_done: bool = True,
        ephemeral: bool = False,
    ) -> None:
        start_wall = time.time()
        text_chunks: list[str] = []
        recent_events: list[dict[str, Any]] = []
        stderr_chunks: list[str] = []
        stderr_lock = threading.Lock()
        result_event: dict[str, Any] | None = None
        cur_rec = self.registry.get_worker(worker_id) or {}
        discovered_sid: str | None = cur_rec.get("session_id")
        if run_id is None:
            run_id = cur_rec.get("run_id")
        timed_out_ev = threading.Event()
        proc: subprocess.Popen[str] | None = None
        timer: threading.Timer | None = None

        w_name = str(cur_rec.get("name") or worker_id)
        model_display = cur_rec.get("resolved_model") or cur_rec.get("requested_model") or "default"
        family = cur_rec.get("family") or infer_model_family(
            model_display, provider=cur_rec.get("provider")
        )
        swarm_id_cur = cur_rec.get("swarm_id")

        def _append_event(ev: dict[str, Any]) -> None:
            recent_events.append(ev)
            if len(recent_events) > 50:
                del recent_events[: len(recent_events) - 50]

        def _is_fenced_owner() -> bool:
            if not run_id:
                return True
            cur = self.registry.get_worker(worker_id)
            if not cur:
                return False
            return not cur.get("run_id") or cur.get("run_id") == run_id

        try:
            proc = subprocess.Popen(
                argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=cwd,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                **hidden_subprocess_kwargs(new_process_group=True),
            )
            with self._cond:
                self._procs[worker_id] = proc
            if _is_fenced_owner():
                self.registry.update_worker(
                    worker_id,
                    status="running",
                    pid=proc.pid,
                    bridge_pid=os.getpid(),
                )
            self._set_live(
                worker_id,
                publish=True,
                force=True,
                turn_run_id=run_id,
                orchestration_run_id=swarm_id_cur,
                swarm_id=swarm_id_cur,
                name=w_name,
                role=cur_rec.get("role"),
                model=model_display,
                family=family,
                family_label=get_family_label(family),
                profile=cur_rec.get("profile") or "default",
                bridge_pid=os.getpid(),
                status="running",
                current_activity="running",
                live_text="",
                recent_events=[],
                turn_started_at=start_wall,
                session_id=discovered_sid,
            )

            if timeout_seconds and timeout_seconds > 0:
                def _on_timeout() -> None:
                    timed_out_ev.set()
                    if proc and proc.poll() is None:
                        try:
                            proc.terminate()
                        except OSError:
                            pass
                        time.sleep(2.0)
                        if proc.poll() is None:
                            if not _kill_process_tree(proc.pid):
                                try:
                                    proc.kill()
                                except OSError:
                                    pass

                timer = threading.Timer(float(timeout_seconds), _on_timeout)
                timer.daemon = True
                timer.start()

            def _read_stderr() -> None:
                nonlocal discovered_sid
                assert proc is not None and proc.stderr is not None
                for raw_line in proc.stderr:
                    with stderr_lock:
                        stderr_chunks.append(raw_line)
                    sid = parse_session_id_from_stderr(raw_line)
                    if sid and not discovered_sid:
                        discovered_sid = sid
                        if _is_fenced_owner():
                            self.registry.update_worker(worker_id, session_id=sid)
                        self._set_live(
                            worker_id,
                            publish=True,
                            force=True,
                            turn_run_id=run_id,
                            session_id=sid,
                        )
                    tail = "".join(stderr_chunks)[-4000:]
                    self._set_live(worker_id, stderr_tail=tail, turn_run_id=run_id)

            stderr_thread = threading.Thread(target=_read_stderr, daemon=True)
            stderr_thread.start()

            if proc.stdin is not None:
                try:
                    proc.stdin.write(prompt)
                    proc.stdin.flush()
                except (BrokenPipeError, OSError):
                    pass
                finally:
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass

            assert proc.stdout is not None
            for raw_line in proc.stdout:
                ev = parse_stream_json_line(raw_line)
                if not ev:
                    continue
                etype = ev.get("type")
                if etype == "system" and ev.get("subtype") == "init":
                    sid = str(ev.get("session_id") or "").strip()
                    if sid and not discovered_sid:
                        discovered_sid = sid
                        if _is_fenced_owner():
                            self.registry.update_worker(worker_id, session_id=sid)
                    init_model = str(ev.get("model") or "").strip()
                    if init_model and _is_fenced_owner():
                        init_fam = infer_model_family(init_model, provider=cur_rec.get("provider"))
                        self.registry.update_worker(
                            worker_id,
                            resolved_model=init_model,
                            family=init_fam,
                        )
                        model_display = init_model
                        family = init_fam
                    _append_event(
                        {"type": "init", "model": init_model, "session_id": sid, "ts": time.time()}
                    )
                    self._set_live(
                        worker_id,
                        publish=True,
                        force=True,
                        turn_run_id=run_id,
                        model=model_display,
                        resolved_model=init_model or None,
                        family=family,
                        family_label=get_family_label(family),
                        session_id=discovered_sid,
                        current_activity="thinking",
                        recent_events=list(recent_events),
                    )
                elif etype == "text":
                    delta = ev.get("text")
                    if delta:
                        text_chunks.append(str(delta))
                        self._set_live(
                            worker_id,
                            publish=True,
                            force=False,
                            turn_run_id=run_id,
                            live_text="".join(text_chunks),
                            current_activity="responding",
                        )
                elif etype == "tool_use":
                    tname = str(ev.get("name") or "unknown")
                    _append_event(
                        {
                            "type": "tool_use",
                            "name": tname,
                            "input_preview": _truncate(
                                json.dumps(ev.get("input"), ensure_ascii=False), 240
                            )
                            if ev.get("input") is not None
                            else "",
                            "ts": time.time(),
                        }
                    )
                    self._set_live(
                        worker_id,
                        publish=True,
                        force=True,
                        turn_run_id=run_id,
                        current_activity=f"tool:{tname}",
                        recent_events=list(recent_events),
                    )
                elif etype == "tool_result":
                    tname = str(ev.get("name") or "unknown")
                    _append_event(
                        {
                            "type": "tool_result",
                            "name": tname,
                            "is_error": bool(ev.get("is_error", False)),
                            "duration_ms": ev.get("duration_ms"),
                            "output_preview": _truncate(ev.get("output"), 240),
                            "ts": time.time(),
                        }
                    )
                    self._set_live(
                        worker_id,
                        publish=True,
                        force=True,
                        turn_run_id=run_id,
                        current_activity="thinking",
                        recent_events=list(recent_events),
                    )
                elif etype == "result":
                    result_event = ev
                    sid = str(ev.get("session_id") or "").strip()
                    if sid:
                        discovered_sid = sid

            rc = proc.wait()
            stderr_thread.join(timeout=3.0)
        except Exception as exc:
            rc = 1
            result_event = {"type": "result", "exit_code": 1, "error": str(exc), "text": ""}
        finally:
            if timer is not None:
                timer.cancel()
            with self._cond:
                self._procs.pop(worker_id, None)

        live_snap = self._get_live_copy(worker_id)
        existing = self.registry.get_worker(worker_id) or {}
        cancel_requested = bool(live_snap.get("cancel_requested")) or bool(
            existing.get("cancel_requested")
        )
        with stderr_lock:
            stderr_tail = "".join(stderr_chunks)[-4000:].strip()

        final_text = ""
        if result_event and result_event.get("text"):
            final_text = str(result_event["text"])
        elif text_chunks:
            final_text = "".join(text_chunks)

        res_exit = (
            int(result_event.get("exit_code"))
            if result_event and result_event.get("exit_code") is not None
            else rc
        )
        err_msg: str | None = None
        if cancel_requested:
            err_msg = "Cancelled by coordinator."
            status = "cancelled"
        elif timed_out_ev.is_set():
            err_msg = f"Timed out after {timeout_seconds}s."
            status = "failed"
        elif result_event and result_event.get("error"):
            err_msg = str(result_event["error"])
            status = "failed"
        elif res_exit != 0 or rc != 0:
            diag_stderr = "\n".join(
                ln
                for ln in stderr_tail.splitlines()
                if ln.strip() and not parse_session_id_from_stderr(ln.strip())
            ).strip()
            err_msg = diag_stderr or f"Hermes exited with code {res_exit or rc}."
            status = "failed"
        else:
            status = "idle"

        tokens = (result_event.get("tokens") if result_event else None) or {}
        duration_ms = (
            int(result_event["duration_ms"])
            if result_event and result_event.get("duration_ms") is not None
            else int((time.time() - start_wall) * 1000)
        )

        updated: dict[str, Any] | None = None
        if _is_fenced_owner():
            new_turns = int(existing.get("turn_count") or 0) + 1
            updated = self.registry.update_worker(
                worker_id,
                status=status,
                pid=None,
                bridge_pid=None,
                cancel_requested=False,
                session_id=discovered_sid,
                last_response=final_text,
                last_error=err_msg,
                exit_code=res_exit,
                tokens=tokens,
                duration_ms=duration_ms,
                current_activity=status,
                recent_events=recent_events[-50:],
                stderr_tail=stderr_tail if status != "idle" else "",
                finished_at=time.time(),
                turn_count=new_turns,
            )
            if updated is not None:
                self._publish_worker_snapshot(updated, force=True)

        swarm_id = (updated or existing).get("swarm_id")
        if post_board_done and swarm_id and _is_fenced_owner():
            preview = _truncate(final_text or err_msg or "(no output)", 600)
            entry = self.registry.post_board(
                swarm_id,
                sender=str((updated or existing).get("name") or worker_id),
                to="coordinator",
                kind="done" if status == "idle" else status,
                text=preview,
                worker_id=worker_id,
                session_id=discovered_sid,
            )
            if entry:
                self.live_store.append_board_message(swarm_id, entry)

        if ephemeral and _is_fenced_owner():
            try:
                self.delete_workers_with_retry([worker_id], cleanup_worktree=False)
            except Exception:
                pass

        with self._cond:
            self._threads.pop(worker_id, None)
            self._live.pop(worker_id, None)
            self._cond.notify_all()

    def _start_turn_thread(
        self,
        worker_id: str,
        prompt: str,
        argv: list[str],
        cwd: str,
        timeout_seconds: float | None,
        *,
        run_id: str | None = None,
        post_board_done: bool = True,
        ephemeral: bool = False,
    ) -> None:
        if self.is_mock:
            target_fn = self._execute_mock_turn
            args: tuple[Any, ...] = (worker_id, prompt, cwd)
            kwargs: dict[str, Any] = {
                "run_id": run_id,
                "post_board_done": post_board_done,
                "ephemeral": ephemeral,
            }
        else:
            target_fn = self._execute_turn
            args = (worker_id, prompt, argv, cwd, timeout_seconds)
            kwargs = {
                "run_id": run_id,
                "post_board_done": post_board_done,
                "ephemeral": ephemeral,
            }

        t = threading.Thread(
            target=target_fn,
            args=args,
            kwargs=kwargs,
            name=f"flock-{worker_id}",
            daemon=True,
        )
        with self._cond:
            self._threads[worker_id] = t
        t.start()

    def _launch_detached_turn(
        self,
        worker_id: str,
        prompt: str,
        argv: list[str],
        cwd: str,
        timeout_seconds: float | None,
        *,
        run_id: str | None = None,
        post_board_done: bool = True,
        ephemeral: bool = False,
    ) -> int:
        """Spawn a detached one-shot supervisor process so non-blocking CLI returns immediately."""
        turns_dir = self.registry.path.parent / ".turns"
        turns_dir.mkdir(parents=True, exist_ok=True)
        payload_path = turns_dir / f"{worker_id}_{run_id or uuid.uuid4().hex[:8]}.json"
        payload = {
            "worker_id": worker_id,
            "run_id": run_id,
            "backend": self.backend,
            "prompt": prompt,
            "argv": argv,
            "cwd": cwd,
            "timeout_seconds": timeout_seconds,
            "state_path": str(self.registry.path),
            "live_path": str(self.live_store.path),
            "local_home": str(self._local_home) if self._local_home else None,
            "roaming_dir": str(self._roaming_dir) if self._roaming_dir else None,
            "hermes_exe": self._hermes_exe_override,
            "post_board_done": post_board_done,
            "ephemeral": ephemeral,
        }
        payload_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

        py_exe = Path(sys.executable)
        if sys.platform == "win32":
            pyw = py_exe.with_name("pythonw.exe")
            exe = str(pyw if pyw.exists() else py_exe)
        else:
            exe = str(py_exe)
        cmd = [exe, "-m", "hermes_flock.runner", "--exec-turn-payload", str(payload_path)]

        kw = hidden_subprocess_kwargs(new_process_group=True)
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                **kw,
            )
            self.registry.update_worker(worker_id, bridge_pid=proc.pid)
            return proc.pid
        except Exception as exc:
            payload_path.unlink(missing_ok=True)
            self.registry.update_worker(
                worker_id,
                status="failed",
                pid=None,
                bridge_pid=None,
                current_activity="failed",
                last_error=f"Failed to launch detached worker supervisor: {exc}",
                finished_at=time.time(),
            )
            raise

    # ── Public Lifecycle Methods ─────────────────────────────────────────

    def spawn_worker(
        self,
        prompt: str,
        *,
        name: str | None = None,
        role: str | None = None,
        model: str | None = None,
        provider: str | None = None,
        profile: str | None = None,
        reasoning: str | None = None,
        cwd: str | None = None,
        worktree: bool = False,
        symlink_deps: list[str] | None = None,
        copy_files: list[str] | None = None,
        visible: bool = False,
        source: str | None = None,
        title: str | None = None,
        toolsets: list[str] | str | None = None,
        skills: list[str] | str | None = None,
        max_turns: int | None = None,
        yolo: bool = True,
        accept_hooks: bool = True,
        checkpoints: bool = False,
        swarm_id: str | None = None,
        previous_worker_id: str | None = None,
        previous_session_id: str | None = None,
        ephemeral: bool = False,
        post_board_done: bool = True,
        detached: bool = False,
        wait: bool = False,
        timeout_seconds: float | None = None,
        has_images: bool = False,
    ) -> dict[str, Any]:
        """Spawn a JIT Hermes (or Mock) worker session, optionally in an isolated git worktree."""
        if not prompt or not str(prompt).strip():
            raise ValueError("Prompt must be non-empty.")

        eff_timeout = float(timeout_seconds if timeout_seconds is not None else self.config.timeout_seconds)
        eff_profile = profile if profile is not None else self.config.default_profile
        catalog = self.discover_catalog()

        resolved_role: str | None = None
        if role and str(role).strip():
            role_spec = resolve_role(
                str(role),
                catalog=catalog,
                config=self.config,
                mock=self.is_mock,
            )
            resolved_role = role_spec.role
            if not model:
                model = role_spec.model
            if not eff_profile or str(eff_profile).strip().lower() == "auto":
                eff_profile = role_spec.profile
            if not provider and role_spec.provider:
                provider = role_spec.provider

        if self.is_mock:
            resolved_profile = (eff_profile or "default").strip()
            if resolved_profile.lower() == "auto":
                resolved_profile = "default"
            resolved_model = (model or "claude-opus-4").strip()
            resolved_provider = provider.strip() if isinstance(provider, str) and provider.strip() else None
            route_info = {"auto_routed_profile": False, "reason": "mock_backend"}
        else:
            resolved_profile, resolved_model, resolved_provider, route_info = resolve_profile_and_model(
                model=model,
                profile=eff_profile,
                provider=provider,
                local_home=self._local_home,
                roaming_dir=self._roaming_dir,
            )

        validate_reasoning_effort(resolved_model, reasoning, config=self.config)
        warnings: list[str] = []
        budget_warn = check_prompt_budget(
            resolved_model, prompt, catalog=catalog, config=self.config
        )
        if budget_warn:
            warnings.append(budget_warn)
        mod_warn = check_modality_compatibility(
            resolved_model, has_images=has_images, catalog=catalog, config=self.config
        )
        if mod_warn:
            warnings.append(mod_warn)

        worker_id = f"hw-{uuid.uuid4().hex[:8]}"
        run_id = uuid.uuid4().hex[:12]
        short_id = worker_id.split("-", 1)[1]
        worker_name = (name or "").strip() or f"{resolved_role or 'worker'}-{short_id}"

        base_cwd = self._resolve_cwd(cwd)
        wt_info = None
        effective_cwd = base_cwd
        if worktree:
            eff_symlinks = (
                symlink_deps if symlink_deps is not None else list(self.config.worktree.symlink_deps)
            )
            eff_copies = (
                copy_files if copy_files is not None else list(self.config.worktree.copy_files)
            )
            wt_info = create_worktree(
                base_cwd,
                worker_name,
                worktree_base=self._worktree_base,
                symlink_deps=eff_symlinks,
                copy_files=eff_copies,
            )
            effective_cwd = wt_info.worktree_path

        chosen_source = (source or ("cli" if visible else "tool")).strip()
        if chosen_source not in VALID_CHAT_SOURCES:
            raise ValueError(
                f"Invalid source {chosen_source!r}; expected one of {sorted(VALID_CHAT_SOURCES)}."
            )

        clean_title = (title or "").strip()
        session_title = (
            f"[flock:{worker_name}:{short_id}] {clean_title}"
            if clean_title
            else f"[flock:{worker_name}:{short_id}]"
        )

        argv: list[str] = []
        if not self.is_mock:
            argv = build_chat_argv(
                hermes_exe=self._hermes_exe(),
                profile=resolved_profile,
                session_id=None,
                cwd=effective_cwd,
                source=chosen_source,
                title=session_title,
                model=resolved_model,
                provider=resolved_provider,
                reasoning=reasoning,
                toolsets=toolsets,
                skills=skills,
                max_turns=max_turns if max_turns is not None else self.config.max_turns,
                yolo=yolo,
                accept_hooks=accept_hooks,
                checkpoints=checkpoints,
            )

        family = infer_model_family(resolved_model, provider=resolved_provider)
        use_detached = bool(detached and not wait)
        now = time.time()
        worker_rec: dict[str, Any] = {
            "worker_id": worker_id,
            "run_id": run_id,
            "name": worker_name,
            "role": resolved_role,
            "backend": self.backend,
            "profile": resolved_profile,
            "requested_model": resolved_model,
            "resolved_model": resolved_model if self.is_mock else None,
            "provider": resolved_provider,
            "family": family,
            "family_label": get_family_label(family),
            "reasoning": reasoning,
            "route_info": route_info,
            "warnings": warnings,
            "ephemeral": bool(ephemeral),
            "cancel_requested": False,
            "session_id": None,
            "title": session_title,
            "source": chosen_source,
            "visible": bool(visible),
            "cwd": effective_cwd,
            "base_cwd": base_cwd,
            "worktree": bool(worktree),
            "worktree_path": wt_info.worktree_path if wt_info else None,
            "worktree_branch": wt_info.branch if wt_info else None,
            "worktree_base_sha": wt_info.base_sha if wt_info else None,
            "repo_root": wt_info.repo_root if wt_info else None,
            "hydrated_symlinks": wt_info.hydrated_symlinks if wt_info else [],
            "copied_files": wt_info.copied_files if wt_info else [],
            "swarm_id": swarm_id,
            "previous_worker_id": previous_worker_id,
            "previous_session_id": previous_session_id,
            "status": "starting",
            "bridge_pid": os.getpid(),
            "current_activity": "starting",
            "turn_count": 0,
            "created_at": now,
            "updated_at": now,
            "turn_started_at": now,
            "finished_at": None,
            "last_prompt_preview": _truncate(prompt, 300),
            "last_response": "",
            "last_error": None,
            "tokens": {},
            "duration_ms": None,
        }
        self.registry.upsert_worker(worker_rec)
        self._publish_worker_snapshot(worker_rec, force=True)

        if swarm_id:
            entry = self.registry.post_board(
                swarm_id,
                sender="coordinator",
                to=worker_name,
                kind="brief",
                text=(
                    f"Spawned on {resolved_profile} ({resolved_model or 'profile-default'}): "
                    f"{_truncate(prompt, 400)}"
                ),
                worker_id=worker_id,
            )
            if entry:
                self.live_store.append_board_message(swarm_id, entry)

        if use_detached:
            self._launch_detached_turn(
                worker_id,
                prompt,
                argv,
                effective_cwd,
                eff_timeout,
                run_id=run_id,
                post_board_done=post_board_done,
                ephemeral=bool(ephemeral),
            )
        else:
            self._start_turn_thread(
                worker_id,
                prompt,
                argv,
                effective_cwd,
                eff_timeout,
                run_id=run_id,
                post_board_done=post_board_done,
            )

        if wait:
            self.wait_workers(
                worker_ids=[worker_id],
                mode="all",
                timeout_seconds=eff_timeout + 8.0,
            )
            status_res = self.get_status(worker_id=worker_id)
            if ephemeral:
                status_res["ephemeral_cleanup"] = self.delete_workers_with_retry(
                    [worker_id], cleanup_worktree=False
                )
            return status_res

        return self.get_status(worker_id=worker_id, include_events=False, include_response=False)

    def _resolve_or_adopt_worker(
        self,
        target: str,
        *,
        profile_hint: str | None = None,
    ) -> dict[str, Any]:
        worker = self.registry.find_worker(target)
        if worker is not None:
            return worker

        if self.is_mock:
            raise KeyError(f"No flock worker found matching {target!r}.")

        if profile_hint and profile_hint.strip().lower() not in ("", "auto"):
            info = read_hermes_session(
                profile_hint.strip(),
                target,
                include_messages=False,
                local_home=self._local_home,
            )
            found_profile = profile_hint.strip()
            resolved_sid = info["session_id"]
        else:
            located = find_session_across_profiles(target, local_home=self._local_home)
            if not located:
                raise KeyError(f"No flock worker or Hermes session found matching {target!r}.")
            found_profile, resolved_sid = located
            info = read_hermes_session(
                found_profile,
                resolved_sid,
                include_messages=False,
                local_home=self._local_home,
            )

        now = time.time()
        wid = f"hw-{uuid.uuid4().hex[:8]}"
        fam = infer_model_family(info.get("model"), provider=info.get("billing_provider"))
        adopted = {
            "worker_id": wid,
            "name": f"session-{resolved_sid[:12]}",
            "backend": "hermes",
            "profile": found_profile,
            "requested_model": info.get("model"),
            "resolved_model": info.get("model"),
            "provider": info.get("billing_provider"),
            "family": fam,
            "family_label": get_family_label(fam),
            "reasoning": None,
            "route_info": {"reason": "adopted_from_state_db"},
            "session_id": resolved_sid,
            "title": info.get("title"),
            "source": info.get("source") or "cli",
            "visible": info.get("source") in ("cli", "tui", "gui"),
            "cwd": info.get("cwd") or self._resolve_cwd(None),
            "base_cwd": info.get("cwd") or self._resolve_cwd(None),
            "worktree": False,
            "worktree_path": None,
            "worktree_branch": None,
            "repo_root": None,
            "swarm_id": None,
            "status": "idle",
            "current_activity": "idle",
            "turn_count": 0,
            "created_at": now,
            "updated_at": now,
            "turn_started_at": None,
            "finished_at": None,
            "last_prompt_preview": "",
            "last_response": "",
            "last_error": None,
            "tokens": {},
            "duration_ms": None,
        }
        return self.registry.upsert_worker(adopted)

    def send_task(
        self,
        target: str,
        prompt: str,
        *,
        profile: str | None = None,
        post_board_done: bool = True,
        detached: bool = False,
        wait: bool = False,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Send a follow-up turn to an existing worker via ``--resume`` (or mock continuity)."""
        if not prompt or not str(prompt).strip():
            raise ValueError("Prompt must be non-empty.")

        eff_timeout = float(timeout_seconds if timeout_seconds is not None else self.config.timeout_seconds)
        worker = self._resolve_or_adopt_worker(target, profile_hint=profile)
        if worker.get("status") in ("starting", "running"):
            raise RuntimeError(
                f"Worker {worker['name']} ({worker['worker_id']}) is already running; "
                "wait for completion or cancel it before sending another turn."
            )
        if worker.get("status") == "deleted":
            raise RuntimeError(
                f"Worker {worker['name']} ({worker['worker_id']}) was deleted and cannot be resumed."
            )
        sid = worker.get("session_id")
        if not sid:
            raise RuntimeError(
                f"Worker {worker['name']} ({worker['worker_id']}) has no recorded session_id to resume."
            )

        is_mock_worker = self.is_mock or worker.get("backend") == "mock" or str(sid).startswith("mock-")
        w_profile = worker.get("profile") or get_active_profile(self._roaming_dir)
        argv: list[str] = []
        if not is_mock_worker:
            argv = build_chat_argv(
                hermes_exe=self._hermes_exe(),
                profile=w_profile,
                session_id=sid,
            )

        eff_cwd = (
            worker.get("cwd")
            if worker.get("cwd") and Path(worker["cwd"]).is_dir()
            else self._resolve_cwd(None)
        )
        run_id = uuid.uuid4().hex[:12]
        use_detached = bool(detached and not wait)

        updated = self.registry.update_worker(
            worker["worker_id"],
            run_id=run_id,
            status="starting",
            bridge_pid=os.getpid(),
            cancel_requested=False,
            current_activity="starting",
            turn_started_at=time.time(),
            last_prompt_preview=_truncate(prompt, 300),
            last_error=None,
        )
        if updated:
            self._publish_worker_snapshot(updated, force=True)

        if worker.get("swarm_id"):
            entry = self.registry.post_board(
                worker["swarm_id"],
                sender="coordinator",
                to=worker["name"],
                kind="followup",
                text=_truncate(prompt, 400),
                worker_id=worker["worker_id"],
                session_id=sid,
            )
            if entry:
                self.live_store.append_board_message(worker["swarm_id"], entry)

        if use_detached:
            self._launch_detached_turn(
                worker["worker_id"],
                prompt,
                argv,
                eff_cwd,
                eff_timeout,
                run_id=run_id,
                post_board_done=post_board_done,
                ephemeral=False,
            )
        elif is_mock_worker:
            t = threading.Thread(
                target=self._execute_mock_turn,
                args=(worker["worker_id"], prompt, eff_cwd),
                kwargs={"run_id": run_id, "post_board_done": post_board_done, "ephemeral": False},
                name=f"flock-{worker['worker_id']}",
                daemon=True,
            )
            with self._cond:
                self._threads[worker["worker_id"]] = t
            t.start()
        else:
            self._start_turn_thread(
                worker["worker_id"],
                prompt,
                argv,
                eff_cwd,
                eff_timeout,
                run_id=run_id,
                post_board_done=post_board_done,
            )

        if wait:
            self.wait_workers(
                worker_ids=[worker["worker_id"]],
                mode="all",
                timeout_seconds=eff_timeout + 8.0,
            )
            return self.get_status(worker_id=worker["worker_id"])

        return self.get_status(
            worker_id=worker["worker_id"], include_events=False, include_response=False
        )

    def dispatch_swarm(
        self,
        title: str,
        tasks: list[dict[str, Any]],
        *,
        mode: str = "flock",
        preset: str | None = None,
        goal: str = "",
        default_model: str | None = None,
        default_provider: str | None = None,
        default_profile: str | None = "auto",
        default_reasoning: str | None = None,
        default_cwd: str | None = None,
        symlink_deps: list[str] | None = None,
        copy_files: list[str] | None = None,
        visible: bool = False,
        yolo: bool = True,
        ephemeral: bool = False,
        detached: bool = False,
        wait: bool = False,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Spawn a coordinated batch of parallel workers sharing a swarm board and run record."""
        if not tasks:
            raise ValueError("Flock dispatch requires at least one task.")

        eff_timeout = float(timeout_seconds if timeout_seconds is not None else self.config.timeout_seconds)
        swarm_id = f"swarm-{uuid.uuid4().hex[:8]}"
        now = time.time()
        self.registry.create_swarm(
            {
                "swarm_id": swarm_id,
                "title": (title or "Hermes Flock").strip(),
                "mode": mode,
                "preset": preset,
                "goal": goal,
                "backend": self.backend,
                "status": "running",
                "created_at": now,
                "worker_ids": [],
            }
        )
        self.live_store.upsert_run(
            swarm_id,
            {
                "swarm_id": swarm_id,
                "title": (title or "Hermes Flock").strip(),
                "mode": mode,
                "preset": preset,
                "goal": goal,
                "backend": self.backend,
                "status": "running",
                "created_at": now,
            },
        )
        init_entry = self.registry.post_board(
            swarm_id,
            sender="coordinator",
            to="all",
            kind="swarm_init",
            text=f"Run '{title}' started with {len(tasks)} worker(s).",
        )
        if init_entry:
            self.live_store.append_board_message(swarm_id, init_entry)

        use_detached = bool(detached and not wait)
        spawned: list[dict[str, Any]] = []
        worker_ids: list[str] = []

        for idx, t in enumerate(tasks, 1):
            if not isinstance(t, dict):
                raise ValueError(f"Task #{idx} must be an object.")
            t_prompt = t.get("prompt")
            if not t_prompt or not str(t_prompt).strip():
                raise ValueError(f"Task #{idx} is missing a non-empty prompt.")
            t_name = t.get("name") or f"worker-{idx}"
            t_visible = bool(t["visible"]) if "visible" in t else visible
            t_yolo = bool(t["yolo"]) if "yolo" in t else yolo
            res = self.spawn_worker(
                prompt=str(t_prompt),
                name=str(t_name),
                role=t.get("role"),
                model=t.get("model") if t.get("model") is not None else default_model,
                provider=t.get("provider") if t.get("provider") is not None else default_provider,
                profile=t.get("profile") if t.get("profile") is not None else default_profile,
                reasoning=t.get("reasoning") if t.get("reasoning") is not None else default_reasoning,
                cwd=t.get("cwd") if t.get("cwd") is not None else default_cwd,
                worktree=bool(t.get("worktree", False)),
                symlink_deps=t.get("symlink_deps") if "symlink_deps" in t else symlink_deps,
                copy_files=t.get("copy_files") if "copy_files" in t else copy_files,
                visible=t_visible,
                source=t.get("source"),
                title=t.get("title") or f"{title}: {t_name}",
                toolsets=t.get("toolsets"),
                skills=t.get("skills"),
                max_turns=t.get("max_turns"),
                yolo=t_yolo,
                accept_hooks=bool(t.get("accept_hooks", True)),
                checkpoints=bool(t.get("checkpoints", False)),
                swarm_id=swarm_id,
                ephemeral=ephemeral,
                detached=use_detached,
                wait=False,
                timeout_seconds=float(t.get("timeout_seconds") or eff_timeout),
            )
            w = res["worker"]
            spawned.append(w)
            worker_ids.append(w["worker_id"])

        self.registry.update_swarm(swarm_id, worker_ids=worker_ids)

        if wait:
            wait_res = self.wait_workers(
                swarm_id=swarm_id,
                mode="all",
                timeout_seconds=eff_timeout + 8.0,
            )
            final_status = "running" if wait_res.get("still_running") else "completed"
            self.registry.update_swarm(swarm_id, status=final_status)
            self.live_store.update_run(
                swarm_id,
                status=final_status,
                finished_at=time.time() if final_status == "completed" else None,
            )
            out: dict[str, Any] = {
                "swarm_id": swarm_id,
                "title": title,
                **wait_res,
            }
            if ephemeral:
                out["ephemeral_cleanup"] = self.delete_workers_with_retry(
                    worker_ids, cleanup_worktree=False
                )
            return out

        return {
            "swarm_id": swarm_id,
            "title": title,
            "worker_count": len(spawned),
            "workers": spawned,
            "board": self.registry.read_board(swarm_id),
        }

    def get_status(
        self,
        *,
        worker_id: str | None = None,
        swarm_id: str | None = None,
        include_events: bool = True,
        include_response: bool = True,
        include_board: bool = True,
    ) -> dict[str, Any]:
        """Inspect status for a single worker, a swarm run, or the entire flock."""
        live_all = self.live_store.read_all()
        if worker_id:
            w = self.registry.find_worker(worker_id)
            if w is None:
                raise KeyError(f"Worker not found: {worker_id!r}")
            view = self._worker_view(
                w,
                include_events=include_events,
                include_response=include_response,
                live_all=live_all,
            )
            out: dict[str, Any] = {"worker": view}
            if include_board and w.get("swarm_id"):
                out["swarm_board"] = self.registry.read_board(w["swarm_id"])[-20:]
            return out

        if swarm_id:
            swarm = self.registry.get_swarm(swarm_id)
            if swarm is None:
                raise KeyError(f"Swarm not found: {swarm_id!r}")
            workers = [
                self._worker_view(
                    w,
                    include_events=include_events,
                    include_response=include_response,
                    live_all=live_all,
                )
                for w in self.registry.list_workers(swarm_id=swarm_id)
            ]
            out = {
                "swarm_id": swarm_id,
                "title": swarm.get("title"),
                "mode": swarm.get("mode") or "flock",
                "status": swarm.get("status") or "active",
                "summary": swarm.get("summary"),
                "workers": workers,
                "counts": self._count_statuses(workers),
            }
            if include_board:
                out["board"] = self.registry.read_board(swarm_id)
            return out

        workers = [
            self._worker_view(
                w,
                include_events=include_events,
                include_response=include_response,
                live_all=live_all,
            )
            for w in self.registry.list_workers()
        ]
        swarms = [
            {
                "swarm_id": s["swarm_id"],
                "title": s.get("title"),
                "mode": s.get("mode") or "flock",
                "status": s.get("status") or "active",
                "created_at": s.get("created_at"),
                "board_count": len(s.get("board") or []),
            }
            for s in self.registry.list_swarms()
        ]
        return {
            "workers": workers,
            "counts": self._count_statuses(workers),
            "swarms": swarms,
        }

    @staticmethod
    def _count_statuses(workers: list[dict[str, Any]]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for w in workers:
            st = str(w.get("status") or "unknown")
            counts[st] = counts.get(st, 0) + 1
        return counts

    def wait_workers(
        self,
        *,
        worker_ids: list[str] | None = None,
        swarm_id: str | None = None,
        mode: str = "any",
        timeout_seconds: float = 120.0,
    ) -> dict[str, Any]:
        """Block until ``any`` or ``all`` target workers complete or *timeout_seconds* elapses."""
        mode_norm = (mode or "any").strip().lower()
        if mode_norm not in ("any", "all"):
            raise ValueError(f"Invalid wait mode {mode!r}; expected 'any' or 'all'.")

        target_ids: list[str] = []
        if worker_ids:
            for tid in worker_ids:
                w = self.registry.find_worker(tid)
                if w is None:
                    raise KeyError(f"Worker not found: {tid!r}")
                target_ids.append(w["worker_id"])
        elif swarm_id:
            swarm_workers = self.registry.list_workers(swarm_id=swarm_id)
            if not swarm_workers:
                raise KeyError(f"No workers found for swarm {swarm_id!r}.")
            target_ids = [w["worker_id"] for w in swarm_workers]
        else:
            target_ids = [
                w["worker_id"]
                for w in self.registry.list_workers()
                if w.get("status") in ("starting", "running")
            ]

        if not target_ids:
            return {
                "completed": [],
                "still_running": [],
                "timed_out": False,
                "swarm_board_tail": self.registry.read_board(swarm_id)[-20:] if swarm_id else [],
            }

        deadline = time.monotonic() + max(0.0, float(timeout_seconds))
        timed_out = False

        def _reconcile_dead_targets_if_needed() -> None:
            my_pid = os.getpid()
            needs_reconcile = False
            for wid in target_ids:
                w = self.registry.get_worker(wid)
                if not w or w.get("status") not in ("starting", "running"):
                    continue
                bp = w.get("bridge_pid")
                if bp is not None and int(bp) == my_pid:
                    continue
                if not is_pid_alive(bp) and not is_pid_alive(w.get("pid")):
                    needs_reconcile = True
                    break
            if needs_reconcile:
                self.registry.reconcile_stale_runs(local_home=self._local_home)

        def _partition() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
            self.registry.reload_if_changed()
            live_all = self.live_store.read_all()
            done_list: list[dict[str, Any]] = []
            run_list: list[dict[str, Any]] = []
            for wid in target_ids:
                w = self.registry.get_worker(wid)
                if w is None:
                    continue
                view = self._worker_view(
                    w, include_events=True, include_response=True, live_all=live_all
                )
                if w.get("status") in ("starting", "running"):
                    run_list.append(view)
                else:
                    done_list.append(view)
            return done_list, run_list

        while True:
            _reconcile_dead_targets_if_needed()
            completed, still_running = _partition()
            if mode_norm == "any" and (completed or not still_running):
                break
            if mode_norm == "all" and not still_running:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            with self._cond:
                completed, still_running = _partition()
                if (mode_norm == "any" and (completed or not still_running)) or (
                    mode_norm == "all" and not still_running
                ):
                    break
                self._cond.wait(timeout=min(remaining, 0.5))

        completed, still_running = _partition()
        return {
            "completed": completed,
            "still_running": still_running,
            "timed_out": timed_out,
            "swarm_board_tail": self.registry.read_board(swarm_id)[-20:] if swarm_id else [],
        }

    def merge_worker_worktree(
        self,
        target: str,
        *,
        strategy: str = "merge",
        commit_message: str | None = None,
        cleanup_after: bool = False,
    ) -> MergeResult:
        """Merge or cherry-pick a worker's isolated worktree branch into its base repository."""
        worker = self.registry.find_worker(target)
        if worker is None:
            raise KeyError(f"Worker not found: {target!r}")
        if not worker.get("worktree_branch") or not worker.get("repo_root"):
            raise ValueError(f"Worker {worker['name']} ({worker['worker_id']}) has no git worktree branch.")

        exclude = [*(worker.get("hydrated_symlinks") or []), *(worker.get("copied_files") or [])]
        res = merge_worktree_branch(
            worker["repo_root"],
            worker["worktree_branch"],
            strategy=strategy,
            base_sha=worker.get("worktree_base_sha"),
            worktree_path=worker.get("worktree_path"),
            commit_message=commit_message,
            auto_commit_dirty=True,
            cleanup_after=cleanup_after,
            exclude_paths=exclude,
        )
        if res.merged and cleanup_after:
            self.registry.update_worker(
                worker["worker_id"],
                worktree=False,
                worktree_path=None,
            )
        return res

    def switch_model(
        self,
        target: str,
        model: str,
        *,
        provider: str | None = None,
        profile: str | None = "auto",
        reasoning: str | None = None,
        carry_context: bool = True,
        max_context_messages: int = 10,
        delete_old_session: bool = False,
        prompt: str | None = None,
        detached: bool = False,
        wait: bool = False,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Hand off an idle worker to a different model while preserving worktree & context."""
        if not model or not str(model).strip():
            raise ValueError("Target model must be non-empty.")

        eff_timeout = float(timeout_seconds if timeout_seconds is not None else self.config.timeout_seconds)
        old_worker = self._resolve_or_adopt_worker(target, profile_hint=None)
        if old_worker.get("status") in ("starting", "running"):
            raise RuntimeError(
                f"Worker {old_worker['name']} ({old_worker['worker_id']}) is still running; "
                "wait or cancel before switching models."
            )

        old_sid = old_worker.get("session_id")
        old_profile = old_worker.get("profile") or get_active_profile(self._roaming_dir)
        context_block = ""

        if carry_context:
            lines: list[str] = []
            if old_sid and not str(old_sid).startswith("mock-"):
                try:
                    transcript = read_hermes_session(
                        old_profile,
                        old_sid,
                        include_messages=True,
                        max_messages=max_context_messages,
                        max_chars_per_msg=1500,
                        local_home=self._local_home,
                    )
                    for msg in transcript.get("messages") or []:
                        role_m = msg.get("role")
                        content = (msg.get("content") or "").strip()
                        if role_m in ("user", "assistant") and content:
                            lines.append(f"[{role_m.upper()}]: {content}")
                except Exception:
                    pass
            if not lines and old_worker.get("last_response"):
                lines.append(
                    f"[PREVIOUS ASSISTANT OUTPUT]: {_truncate(old_worker['last_response'], 2500)}"
                )
            if lines:
                old_model_label = (
                    old_worker.get("resolved_model") or old_worker.get("requested_model") or "default"
                )
                context_block = (
                    f"[Model Handoff Context from session {old_sid or old_worker['worker_id']} "
                    f"({old_profile}/{old_model_label})]\n"
                    + "\n\n".join(lines)
                    + "\n\n---\n"
                )

        task_prompt = (prompt or "").strip() or "Review the handoff context above and continue the task."
        combined_prompt = f"{context_block}{task_prompt}" if context_block else task_prompt
        eff_cwd = (
            old_worker.get("worktree_path") or old_worker.get("cwd") or self._resolve_cwd(None)
        )

        self.registry.update_worker(old_worker["worker_id"], status="handed_off")
        spawn_res = self.spawn_worker(
            prompt=combined_prompt,
            name=old_worker.get("name"),
            role=old_worker.get("role"),
            model=model,
            provider=provider,
            profile=profile,
            reasoning=reasoning,
            cwd=eff_cwd,
            worktree=False,
            visible=bool(old_worker.get("visible", False)),
            source=old_worker.get("source") if old_worker.get("source") in VALID_CHAT_SOURCES else None,
            title=f"Handoff: {old_worker.get('name')}",
            swarm_id=old_worker.get("swarm_id"),
            previous_worker_id=old_worker["worker_id"],
            previous_session_id=old_sid,
            detached=bool(detached and not wait),
            wait=wait,
            timeout_seconds=eff_timeout,
        )

        new_w = spawn_res["worker"]
        if old_worker.get("worktree") and old_worker.get("worktree_path"):
            updated_new = self.registry.update_worker(
                new_w["worker_id"],
                worktree=True,
                worktree_path=old_worker.get("worktree_path"),
                worktree_branch=old_worker.get("worktree_branch"),
                worktree_base_sha=old_worker.get("worktree_base_sha"),
                repo_root=old_worker.get("repo_root"),
                hydrated_symlinks=old_worker.get("hydrated_symlinks") or [],
                copied_files=old_worker.get("copied_files") or [],
            )
            if updated_new:
                spawn_res["worker"] = updated_new

        deleted_old: dict[str, Any] | None = None
        if delete_old_session and old_sid:
            deleted_old = self.delete_session(
                target=old_worker["worker_id"],
                cleanup_worktree=False,
            )

        spawn_res["previous_worker_id"] = old_worker["worker_id"]
        spawn_res["previous_session_id"] = old_sid
        if deleted_old is not None:
            spawn_res["deleted_old_session"] = deleted_old
        return spawn_res

    def delete_workers_with_retry(
        self,
        worker_ids: list[str],
        *,
        cleanup_worktree: bool = False,
        delete_branch: bool = False,
        retries: int = 4,
    ) -> dict[str, Any]:
        """Delete finished workers' Hermes sessions, retrying on transient session-busy locks."""
        transient_markers = (
            "session_busy",
            "active turn lease",
            "compression lock",
            "cannot delete active session",
        )
        deleted: list[dict[str, Any]] = []
        skipped_running: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []

        for wid in worker_ids:
            if not wid:
                continue
            last_res: dict[str, Any] | None = None
            for attempt in range(max(1, int(retries))):
                try:
                    last_res = self.delete_session(
                        target=wid,
                        cleanup_worktree=cleanup_worktree,
                        delete_branch=delete_branch,
                    )
                except Exception as exc:
                    last_res = {
                        "deleted": [],
                        "skipped_running": [],
                        "errors": [{"worker_id": wid, "error": str(exc)}],
                    }
                errs = last_res.get("errors") or []
                err_blob = " ".join(str(e).lower() for e in errs)
                if not errs or not any(m in err_blob for m in transient_markers):
                    break
                if attempt < retries - 1:
                    time.sleep(float(attempt + 1))
            if last_res:
                deleted.extend(last_res.get("deleted") or [])
                skipped_running.extend(last_res.get("skipped_running") or [])
                errors.extend(last_res.get("errors") or [])

        return {
            "deleted_count": len(deleted),
            "deleted": deleted,
            "skipped_running": skipped_running,
            "errors": errors,
        }

    def cancel_worker(
        self,
        target: str,
        *,
        delete_session: bool = False,
        cleanup_worktree: bool = False,
        delete_branch: bool = False,
    ) -> dict[str, Any]:
        """Cancel a running worker cleanly across processes (image-verified tree kill)."""
        worker = self.registry.find_worker(target)
        if worker is None:
            raise KeyError(f"Worker not found: {target!r}")
        wid = worker["worker_id"]
        run_id = worker.get("run_id")

        self.registry.update_worker(wid, cancel_requested=True, current_activity="cancelling")
        self._set_live(wid, cancel_requested=True, current_activity="cancelling", turn_run_id=run_id)
        with self._cond:
            proc = self._procs.get(wid)

        terminated = False
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
                terminated = True
            except subprocess.TimeoutExpired:
                terminated = _kill_process_tree(proc.pid)
                if not terminated:
                    try:
                        proc.kill()
                        proc.wait(timeout=2.0)
                        terminated = True
                    except OSError:
                        pass
            except OSError:
                pass
        else:
            fresh = self.registry.get_worker(wid) or worker
            wpid = fresh.get("pid")
            if wpid and is_pid_alive(wpid) and _is_hermes_pid(wpid):
                terminated = _kill_process_tree(wpid)

        with self._cond:
            t = self._threads.get(wid)
        if t is not None and t.is_alive():
            t.join(timeout=4.0)
        elif terminated:
            time.sleep(0.25)

        cur_after = self.registry.get_worker(wid) or worker
        if cur_after.get("status") in ("starting", "running"):
            upd = self.registry.update_worker(
                wid,
                status="cancelled",
                pid=None,
                bridge_pid=None,
                current_activity="cancelled",
                last_error="Cancelled by coordinator.",
                finished_at=time.time(),
            )
            if upd:
                self._publish_worker_snapshot(upd, force=True)
        with self._cond:
            self._cond.notify_all()

        result: dict[str, Any] = {
            "worker": self.get_status(worker_id=wid)["worker"],
            "subprocess_terminated": terminated,
        }

        if delete_session:
            result["delete_result"] = self.delete_workers_with_retry(
                [wid],
                cleanup_worktree=cleanup_worktree,
                delete_branch=delete_branch,
            )
        elif cleanup_worktree and worker.get("worktree_path") and worker.get("repo_root"):
            wt_res = remove_worktree(
                worker["repo_root"],
                worker["worktree_path"],
                branch=worker.get("worktree_branch"),
                delete_branch=delete_branch,
                hydrated_symlinks=worker.get("hydrated_symlinks"),
            )
            self.registry.update_worker(wid, worktree=False, worktree_path=None)
            result["worktree_cleanup"] = wt_res

        return result

    def list_sessions(
        self,
        *,
        profile: str | None = None,
        bridge_only: bool = False,
        source: str | None = None,
        search: str | None = None,
        cwd_filter: str | None = None,
        include_archived: bool = False,
        limit: int = 30,
    ) -> dict[str, Any]:
        """List tracked flock workers and/or read-only Hermes ``state.db`` sessions."""
        bridge_workers = self.registry.list_workers(include_deleted=False)
        by_sid = {w["session_id"]: w for w in bridge_workers if w.get("session_id")}

        if bridge_only or self.is_mock:
            filtered: list[dict[str, Any]] = []
            needle = (search or "").strip().lower()
            for w in bridge_workers:
                if profile and profile not in ("all", "auto") and w.get("profile") != profile:
                    continue
                if source and w.get("source") != source:
                    continue
                if cwd_filter and cwd_filter.lower() not in str(w.get("cwd") or "").lower():
                    continue
                if needle and (
                    needle not in str(w.get("name") or "").lower()
                    and needle not in str(w.get("title") or "").lower()
                    and needle not in str(w.get("session_id") or "").lower()
                ):
                    continue
                filtered.append(self._worker_view(w, include_events=False, include_response=False))
            return {
                "bridge_only": True,
                "count": len(filtered[:limit]),
                "sessions": filtered[:limit],
            }

        if profile and profile.strip().lower() not in ("", "all", "auto"):
            target_profiles = [profile.strip()]
        else:
            target_profiles = [
                p["name"]
                for p in list_profiles(local_home=self._local_home, roaming_dir=self._roaming_dir)
            ]

        rows: list[dict[str, Any]] = []
        for pname in target_profiles:
            try:
                p_rows = query_hermes_sessions(
                    pname,
                    limit=limit,
                    source=source,
                    search=search,
                    cwd_filter=cwd_filter,
                    include_archived=include_archived,
                    local_home=self._local_home,
                )
            except (FileNotFoundError, ValueError):
                continue
            for r in p_rows:
                bw = by_sid.get(r["session_id"])
                if bw:
                    r["bridge_worker_id"] = bw["worker_id"]
                    r["worker_name"] = bw["name"]
                    r["swarm_id"] = bw.get("swarm_id")
                    r["bridge_status"] = bw.get("status")
                rows.append(r)

        rows.sort(
            key=lambda x: float(x.get("last_activity_at") or x.get("started_at") or 0),
            reverse=True,
        )
        rows = rows[: max(1, int(limit))]
        return {
            "bridge_only": False,
            "count": len(rows),
            "sessions": rows,
        }

    def read_session(
        self,
        target: str,
        *,
        profile: str | None = None,
        include_messages: bool = True,
        max_messages: int = 50,
        max_chars_per_msg: int = 4000,
    ) -> dict[str, Any]:
        """Read a worker's status and its read-only Hermes ``state.db`` transcript."""
        worker = self.registry.find_worker(target)
        if worker is not None:
            sid = worker.get("session_id")
            w_profile = profile or worker.get("profile") or get_active_profile(self._roaming_dir)
            if not sid or str(sid).startswith("mock-"):
                return {
                    "worker": self._worker_view(worker, include_events=True, include_response=True),
                    "transcript": None,
                    "note": "Mock session or unpersisted Hermes session_id.",
                }
            transcript = read_hermes_session(
                w_profile,
                sid,
                include_messages=include_messages,
                max_messages=max_messages,
                max_chars_per_msg=max_chars_per_msg,
                local_home=self._local_home,
            )
            return {
                "worker": self._worker_view(worker, include_events=True, include_response=True),
                "transcript": transcript,
            }

        if profile and profile.strip().lower() not in ("", "auto"):
            transcript = read_hermes_session(
                profile.strip(),
                target,
                include_messages=include_messages,
                max_messages=max_messages,
                max_chars_per_msg=max_chars_per_msg,
                local_home=self._local_home,
            )
            return {"worker": None, "transcript": transcript}

        located = find_session_across_profiles(target, local_home=self._local_home)
        if not located:
            raise KeyError(f"No worker or Hermes session found matching {target!r}.")
        found_profile, resolved_sid = located
        transcript = read_hermes_session(
            found_profile,
            resolved_sid,
            include_messages=include_messages,
            max_messages=max_messages,
            max_chars_per_msg=max_chars_per_msg,
            local_home=self._local_home,
        )
        return {"worker": None, "transcript": transcript}

    def delete_session(
        self,
        *,
        target: str | None = None,
        session_ids: list[str] | None = None,
        swarm_id: str | None = None,
        cleanup_bridge: bool = False,
        profile: str | None = None,
        cleanup_worktree: bool = True,
        delete_branch: bool = False,
        discard_if_lost: bool = False,
    ) -> dict[str, Any]:
        """Delete finished sessions (and optionally their isolated git worktrees)."""
        items_to_delete: list[dict[str, Any]] = []
        skipped_running: list[dict[str, Any]] = []

        def _queue_worker(w: dict[str, Any]) -> None:
            if w.get("status") in ("starting", "running"):
                skipped_running.append(
                    {
                        "worker_id": w["worker_id"],
                        "name": w.get("name"),
                        "session_id": w.get("session_id"),
                        "reason": "still_running",
                    }
                )
                return
            items_to_delete.append(
                {"worker": w, "session_id": w.get("session_id"), "profile": w.get("profile")}
            )

        if target:
            w = self.registry.find_worker(target)
            if w is not None:
                _queue_worker(w)
            else:
                if profile and profile.strip().lower() not in ("", "auto"):
                    p_name, sid_resolved = profile.strip(), target
                else:
                    located = find_session_across_profiles(target, local_home=self._local_home)
                    p_name, sid_resolved = (
                        located if located else (get_active_profile(self._roaming_dir), target)
                    )
                items_to_delete.append(
                    {"worker": None, "session_id": sid_resolved, "profile": p_name}
                )

        if session_ids:
            for raw_sid in session_ids:
                w = self.registry.find_worker(raw_sid)
                if w is not None:
                    _queue_worker(w)
                else:
                    if profile and profile.strip().lower() not in ("", "auto"):
                        p_name, sid_resolved = profile.strip(), raw_sid
                    else:
                        located = find_session_across_profiles(raw_sid, local_home=self._local_home)
                        p_name, sid_resolved = (
                            located if located else (get_active_profile(self._roaming_dir), raw_sid)
                        )
                    items_to_delete.append(
                        {"worker": None, "session_id": sid_resolved, "profile": p_name}
                    )

        if swarm_id:
            for w in self.registry.list_workers(swarm_id=swarm_id):
                _queue_worker(w)

        if cleanup_bridge:
            for w in self.registry.list_workers(include_deleted=False):
                _queue_worker(w)

        if not items_to_delete and not skipped_running:
            raise ValueError("Specify target, session_ids, swarm_id, or cleanup_bridge=True.")

        deleted: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        seen_keys: set[tuple[str | None, str | None]] = set()

        for entry in items_to_delete:
            w = entry["worker"]
            wid = w["worker_id"] if w else None
            sid = entry["session_id"]
            dedup_key = (wid, sid)
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            w_profile = entry["profile"] or profile or get_active_profile(self._roaming_dir)
            if w_profile == "auto":
                w_profile = get_active_profile(self._roaming_dir)

            session_deleted = False
            already_missing = False
            err_detail: str | None = None

            if not sid or str(sid).startswith("mock-") or (w and w.get("backend") == "mock"):
                session_deleted = True
            else:
                res = self._run_hermes_cli(["sessions", "delete", "--yes", sid], profile=w_profile)
                combined = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
                if res.returncode == 0:
                    session_deleted = True
                elif "No session" in combined:
                    already_missing = True
                elif discard_if_lost and any(
                    marker in combined.lower()
                    for marker in ("discard", "unknown_execution", "active turn lease", "compression lock")
                ):
                    self._run_hermes_cli(["sessions", "discard", sid, "--yes"], profile=w_profile)
                    res2 = self._run_hermes_cli(["sessions", "delete", "--yes", sid], profile=w_profile)
                    combined2 = ((res2.stdout or "") + "\n" + (res2.stderr or "")).strip()
                    if res2.returncode == 0:
                        session_deleted = True
                    elif "No session" in combined2:
                        already_missing = True
                    else:
                        err_detail = combined2 or f"delete failed with exit code {res2.returncode}"
                else:
                    err_detail = combined or f"delete failed with exit code {res.returncode}"

            wt_res = None
            if (
                cleanup_worktree
                and w
                and w.get("worktree_path")
                and w.get("repo_root")
                and (session_deleted or already_missing)
            ):
                wt_res = remove_worktree(
                    w["repo_root"],
                    w["worktree_path"],
                    branch=w.get("worktree_branch"),
                    delete_branch=delete_branch,
                    hydrated_symlinks=w.get("hydrated_symlinks"),
                )

            if err_detail:
                errors.append(
                    {
                        "worker_id": wid,
                        "session_id": sid,
                        "profile": w_profile,
                        "error": err_detail,
                    }
                )
            else:
                if wid:
                    if cleanup_bridge:
                        self.registry.remove_worker(wid)
                    else:
                        self.registry.update_worker(
                            wid,
                            status="deleted",
                            current_activity="deleted",
                            worktree_path=None if wt_res else (w or {}).get("worktree_path"),
                        )
                deleted.append(
                    {
                        "worker_id": wid,
                        "session_id": sid,
                        "profile": w_profile,
                        "already_missing": already_missing,
                        "worktree_cleanup": wt_res,
                    }
                )

        return {
            "deleted_count": len(deleted),
            "deleted": deleted,
            "skipped_running": skipped_running,
            "errors": errors,
        }

    def manage_session(
        self,
        action: str,
        *,
        target: str | None = None,
        profile: str | None = None,
        title: str | None = None,
        filters: dict[str, Any] | None = None,
        dry_run: bool = True,
        delete_branch: bool = False,
        message: str | None = None,
        to: str = "all",
        since_seq: int = 0,
    ) -> dict[str, Any]:
        """Manage boards, worktrees, and Hermes session lifecycle operations."""
        act = (action or "").strip().lower()
        filters = filters or {}

        if act in ("board_post", "board_read"):
            if not target:
                raise ValueError("Pass swarm_id as 'target' for board actions.")
            if act == "board_read":
                return {
                    "swarm_id": target,
                    "board": self.registry.read_board(target, since_seq=since_seq),
                }
            if not message:
                raise ValueError("Pass 'message' for board_post.")
            entry = self.registry.post_board(
                target, sender="coordinator", to=to or "all", kind="note", text=message
            )
            if entry is None:
                raise KeyError(f"Swarm not found: {target!r}")
            self.live_store.append_board_message(target, entry)
            return {"posted": entry}

        if act in ("worktree_diff", "worktree_remove"):
            if not target:
                raise ValueError(f"Action {act!r} requires 'target' (worker_id, name, or session_id).")
            w = self.registry.find_worker(target)
            if w is None or not w.get("worktree_path"):
                raise KeyError(f"No worktree recorded for worker {target!r}.")
            if act == "worktree_diff":
                return inspect_worktree(
                    w["worktree_path"],
                    base_sha=w.get("worktree_base_sha"),
                    ignore_untracked=[*(w.get("hydrated_symlinks") or []), *(w.get("copied_files") or [])],
                ).to_dict()
            wt_res = remove_worktree(
                w["repo_root"],
                w["worktree_path"],
                branch=w.get("worktree_branch"),
                delete_branch=delete_branch,
                hydrated_symlinks=w.get("hydrated_symlinks"),
            )
            self.registry.update_worker(w["worker_id"], worktree=False, worktree_path=None)
            return wt_res

        def _resolve_sid_and_profile() -> tuple[str, str, dict[str, Any] | None]:
            if not target:
                raise ValueError(f"Action {act!r} requires 'target'.")
            w = self.registry.find_worker(target)
            if w is not None:
                if not w.get("session_id"):
                    raise ValueError(f"Worker {target!r} has no session_id.")
                return (
                    w["session_id"],
                    profile or w.get("profile") or get_active_profile(self._roaming_dir),
                    w,
                )
            if profile and profile.strip().lower() not in ("", "auto"):
                return target, profile.strip(), None
            located = find_session_across_profiles(target, local_home=self._local_home)
            if located:
                return located[1], located[0], None
            return target, get_active_profile(self._roaming_dir), None

        if act == "rename":
            if not title or not title.strip():
                raise ValueError("Action 'rename' requires a non-empty 'title'.")
            sid, prof, w = _resolve_sid_and_profile()
            if str(sid).startswith("mock-"):
                if w is not None:
                    self.registry.update_worker(w["worker_id"], title=title.strip())
                return {"action": "rename", "session_id": sid, "profile": prof, "title": title.strip(), "output": "mock renamed"}
            res = self._run_hermes_cli(["sessions", "rename", sid, title.strip()], profile=prof)
            if res.returncode != 0:
                raise RuntimeError((res.stderr or res.stdout).strip() or "rename failed")
            if w is not None:
                self.registry.update_worker(w["worker_id"], title=title.strip())
            return {
                "action": "rename",
                "session_id": sid,
                "profile": prof,
                "title": title.strip(),
                "output": res.stdout.strip(),
            }

        if act in ("pin", "unpin", "discard"):
            sid, prof, _ = _resolve_sid_and_profile()
            if str(sid).startswith("mock-"):
                return {"action": act, "session_id": sid, "profile": prof, "output": f"mock {act}"}
            cmd = ["sessions", act, sid]
            if act == "discard":
                cmd.append("--yes")
            res = self._run_hermes_cli(cmd, profile=prof)
            if res.returncode != 0:
                raise RuntimeError((res.stderr or res.stdout).strip() or f"{act} failed")
            return {"action": act, "session_id": sid, "profile": prof, "output": res.stdout.strip()}

        if act in ("archive", "prune"):
            prof = (
                profile
                if profile and profile not in ("auto", "all")
                else get_active_profile(self._roaming_dir)
            )
            cmd = ["sessions", act]
            flag_map = {
                "older_than": "--older-than",
                "newer_than": "--newer-than",
                "source": "--source",
                "title": "--title",
                "cwd": "--cwd",
                "model": "--model",
                "provider": "--provider",
            }
            for k, flag in flag_map.items():
                if filters.get(k):
                    cmd.extend([flag, str(filters[k])])
            if filters.get("include_archived") and act == "prune":
                cmd.append("--include-archived")
            if filters.get("include_pinned") and act == "prune":
                cmd.append("--include-pinned")
            if filters.get("include_open") and act == "archive":
                cmd.append("--include-open")

            if act == "archive" and not any(filters.get(k) for k in flag_map):
                raise ValueError(
                    "Action 'archive' requires at least one filter (e.g. title, source, older_than)."
                )

            cmd.append("--dry-run" if dry_run else "--yes")
            res = self._run_hermes_cli(cmd, profile=prof, timeout=60)
            return {
                "action": act,
                "profile": prof,
                "dry_run": dry_run,
                "exit_code": res.returncode,
                "output": (res.stdout or res.stderr).strip(),
            }

        raise ValueError(
            f"Unknown manage_session action {action!r}. Expected one of: "
            "rename, archive, pin, unpin, prune, discard, worktree_diff, worktree_remove, board_post, board_read."
        )


# Backwards-compatible alias
HermesBridge = FlockRunner


def exec_turn_payload(payload_path: str | Path) -> dict[str, Any]:
    """Execute one detached worker turn serialized to JSON by ``_launch_detached_turn``."""
    ppath = Path(payload_path).expanduser().resolve()
    payload = json.loads(ppath.read_text(encoding="utf-8", errors="replace"))
    try:
        runner = FlockRunner(
            backend=payload.get("backend") or "hermes",
            state_path=Path(payload["state_path"]),
            live_path=Path(payload["live_path"]),
            local_home=Path(payload["local_home"]) if payload.get("local_home") else None,
            roaming_dir=Path(payload["roaming_dir"]) if payload.get("roaming_dir") else None,
            hermes_exe=payload.get("hermes_exe"),
            reconcile=False,
        )
        if runner.is_mock:
            runner._execute_mock_turn(
                worker_id=payload["worker_id"],
                prompt=payload["prompt"],
                cwd=payload["cwd"],
                run_id=payload.get("run_id"),
                post_board_done=bool(payload.get("post_board_done", True)),
                ephemeral=bool(payload.get("ephemeral", False)),
            )
        else:
            runner._execute_turn(
                worker_id=payload["worker_id"],
                prompt=payload["prompt"],
                argv=payload["argv"],
                cwd=payload["cwd"],
                timeout_seconds=payload.get("timeout_seconds"),
                run_id=payload.get("run_id"),
                post_board_done=bool(payload.get("post_board_done", True)),
                ephemeral=bool(payload.get("ephemeral", False)),
            )
        return {"executed": True, "worker_id": payload["worker_id"]}
    finally:
        try:
            ppath.unlink(missing_ok=True)
        except OSError:
            pass


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--exec-turn-payload":
        exec_turn_payload(sys.argv[2])
