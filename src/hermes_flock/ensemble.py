"""Provider-agnostic multi-family orchestration topologies for hermes-flock.

Implements five zero-daemon JIT multi-agent workflows with live telemetry emission
to ``LiveTelemetryStore`` and seamless support for both live Hermes CLI execution
and the deterministic zero-API ``backend="mock"`` engine:

1. ``run_council`` — Cross-family proposals, blind anonymization, and Red-Team Judge.
2. ``run_code_race`` — Competitive Best-of-N coding in isolated git worktrees with
   deterministic ``verify_cmd`` checks, unified diffs, blind judging, and merge helpers.
3. ``run_build_verify`` — Optional Scout -> Builder -> deterministic checks ->
   guaranteed different-family adversarial Reviewer -> automated ``--resume`` fix loop.
4. ``run_flock_loop`` — Peer-to-peer ``@mention`` autonomous swarm loop with standby
   specialists, ``--resume`` continuity, ``[done]`` protocol, and budget guards.
5. ``run_flock`` — Parallel task fan-out with optional cross-family synthesis, plus
   ``merge_race_winner`` convenience wrapper.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

from .config import FlockConfig, hidden_subprocess_kwargs
from .roles import (
    check_prompt_budget,
    get_family_label,
    infer_model_family,
    pick_cross_family_panel,
    pick_cross_family_verifier,
    resolve_model_or_role,
)
from .runner import FlockRunner
from .worktree import inspect_worktree, merge_worktree_branch, remove_worktree

VALID_PRESETS: tuple[str, ...] = ("fast", "balanced", "max")
_RACE_PRESET_COUNTS: dict[str, int] = {"fast": 2, "balanced": 2, "max": 3}

_PROPOSAL_WINNER_RE = re.compile(
    r"WINNER\s*:\s*(Proposal\s+[A-Z0-9]+)\b", re.IGNORECASE
)
_CANDIDATE_WINNER_RE = re.compile(
    r"WINNER\s*:\s*(Candidate\s+[A-Z0-9]+|NONE)\b", re.IGNORECASE
)
_VERDICT_RE = re.compile(r"VERDICT\s*:\s*(PASS|FAIL)\b", re.IGNORECASE)
_FINDING_RE = re.compile(
    r"^\s*(?:[-*+]|\d+\.)?\s*\[?(BLOCKER|MAJOR|MINOR)\]?\s*[:\-–—]?\s*(.+)$",
    re.IGNORECASE,
)
_MENTION_RE = re.compile(r"(?<![A-Za-z0-9_.-])@([a-zA-Z0-9_-]+)")
_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`[^`\n]*`")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", re.IGNORECASE)

_BRAND_REDACT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bclaude(?:[-_.\s][a-z0-9.-]+)*\b", re.IGNORECASE),
    re.compile(r"\bgpt[-_.]?\d+(?:[-_.][a-z0-9.-]+)*\b", re.IGNORECASE),
    re.compile(r"\bdeepseek(?:[-_.][a-z0-9.-]+)*\b", re.IGNORECASE),
    re.compile(r"\bgemini(?:[-_.][a-z0-9.-]+)*\b", re.IGNORECASE),
    re.compile(r"\bgrok(?:[-_.][a-z0-9.-]+)*\b", re.IGNORECASE),
    re.compile(r"\bmistral(?:[-_.][a-z0-9.-]+)*\b", re.IGNORECASE),
    re.compile(r"\bcodestral(?:[-_.][a-z0-9.-]+)*\b", re.IGNORECASE),
    re.compile(r"\bqwen(?:[-_.][a-z0-9.-]+)*\b", re.IGNORECASE),
    re.compile(r"\bllama(?:[-_.][a-z0-9.-]+)*\b", re.IGNORECASE),
    re.compile(r"\bo[134](?:[-_.]?(?:pro|mini))?\b", re.IGNORECASE),
    re.compile(
        r"\b(?:anthropic|openai|xai|x\.ai|google|vertex|ollama|lmstudio)\b",
        re.IGNORECASE,
    ),
)

_REDACT_STOPWORDS = frozenset(
    {
        "auto",
        "default",
        "other",
        "local",
        "mock",
        "model",
        "worker",
        "builder",
        "architect",
        "verifier",
        "scout",
        "planner",
        "reasoner",
        "redteam",
        "fast",
        "utility",
        "proposal",
        "candidate",
        "none",
        "pass",
        "fail",
    }
)


# ── Internal Helpers ─────────────────────────────────────────────────────────


def _ensure_runner(
    runner: FlockRunner | None = None,
    *,
    backend: str | None = None,
    config: FlockConfig | None = None,
    state_path: Path | None = None,
    live_path: Path | None = None,
    local_home: Path | None = None,
    roaming_dir: Path | None = None,
    worktree_base: Path | None = None,
) -> FlockRunner:
    """Return *runner* if provided, otherwise instantiate a fresh ``FlockRunner``."""
    if runner is not None:
        return runner
    return FlockRunner(
        config=config,
        backend=backend,
        state_path=state_path,
        live_path=live_path,
        local_home=local_home,
        roaming_dir=roaming_dir,
        worktree_base=worktree_base,
        reconcile=False,
    )


def _effective_catalog(runner: FlockRunner) -> dict[str, Any] | None:
    """Return discovered Hermes catalog for live runs, or ``None`` for clean deterministic mock runs."""
    if runner.is_mock:
        return None
    return runner.discover_catalog()


def _label_letter(idx: int) -> str:
    """Return ``A``, ``B``, ..., ``Z``, ``AA``, ... for zero-based *idx*."""
    if 0 <= idx < 26:
        return chr(65 + idx)
    return str(idx + 1)


def _lookup_catalog_meta(
    model: str | None,
    catalog: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if not model or not isinstance(catalog, dict):
        return None
    target = model.strip().lower()
    raw = catalog.get("all_models") or []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        if (
            str(entry.get("alias") or "").strip().lower() == target
            or str(entry.get("model_id") or "").strip().lower() == target
        ):
            return entry
    return None


def _resolve_family(
    model: str | None,
    catalog: dict[str, Any] | None,
    config: FlockConfig | None = None,
) -> str:
    if not model:
        return "other"
    norm = model.strip().lower().replace("-", "_")
    if config is not None and norm in config.roles and config.roles[norm].family:
        return str(config.roles[norm].family).strip().lower()
    entry = _lookup_catalog_meta(model, catalog)
    if entry:
        fam = infer_model_family(
            str(entry.get("model_id") or model),
            provider=str(entry.get("provider") or ""),
            base_url=str(entry.get("base_url") or ""),
        )
        if fam != "other":
            return fam
    return infer_model_family(model)


def _post_board(
    runner: FlockRunner,
    swarm_id: str,
    *,
    sender: str,
    text: str,
    kind: str = "note",
    to: str = "all",
    worker_id: str | None = None,
    session_id: str | None = None,
) -> dict[str, Any] | None:
    """Post a `#seq` message to both ``BridgeRegistry`` and ``LiveTelemetryStore``."""
    entry = runner.registry.post_board(
        swarm_id,
        sender=sender,
        to=to,
        kind=kind,
        text=text,
        worker_id=worker_id,
        session_id=session_id,
    )
    if entry:
        runner.live_store.append_board_message(swarm_id, entry)
    return entry


def _deterministic_order(
    items: list[dict[str, Any]],
    *,
    seed_material: str,
    shuffle: bool = True,
    shuffle_seed: int | None = None,
) -> list[dict[str, Any]]:
    """Return items in deterministic canonical order, optionally deterministically shuffled."""
    ordered = sorted(
        items,
        key=lambda item: (
            float(item.get("created_at") or 0.0),
            str(item.get("name") or ""),
            str(item.get("worker_id") or ""),
        ),
    )
    if not shuffle or len(ordered) <= 1:
        return ordered
    if shuffle_seed is not None:
        seed_val = int(shuffle_seed)
    else:
        seed_val = int(hashlib.sha256(seed_material.encode("utf-8")).hexdigest()[:12], 16)
    out = list(ordered)
    random.Random(seed_val).shuffle(out)
    return out


def _anonymize_text(
    text: str,
    *,
    extra_tokens: list[str] | None = None,
    placeholder: str = "[redacted-model]",
) -> str:
    """Strip model, alias, family, and provider identifiers to prevent judge brand bias."""
    if not text:
        return ""
    out = text

    # Redact dynamic participating model/provider tokens (longest first to avoid partial leftovers)
    cleaned_tokens: list[str] = []
    seen: set[str] = set()
    for raw in extra_tokens or []:
        tok = str(raw or "").strip()
        if len(tok) < 3:
            continue
        low = tok.lower()
        if low in _REDACT_STOPWORDS or low in seen:
            continue
        seen.add(low)
        cleaned_tokens.append(tok)
    cleaned_tokens.sort(key=len, reverse=True)

    for tok in cleaned_tokens:
        pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(tok)}(?![A-Za-z0-9_])", re.IGNORECASE)
        out = pat.sub(placeholder, out)

    for pattern in _BRAND_REDACT_PATTERNS:
        out = pattern.sub(placeholder, out)

    # Collapse redundant adjacent placeholders such as `([redacted-model] / [redacted-model])`
    dup_pair = re.compile(
        rf"{re.escape(placeholder)}\s*[/|,-]\s*{re.escape(placeholder)}",
        re.IGNORECASE,
    )
    while dup_pair.search(out):
        out = dup_pair.sub(placeholder, out)
    return out


def _is_git_repo(path: str | Path) -> bool:
    p = Path(path)
    if not p.is_dir():
        return False
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=str(p),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            **hidden_subprocess_kwargs(),
        )
        return res.returncode == 0 and res.stdout.strip().lower() == "true"
    except Exception:
        return False


def run_verify_cmd(
    cmd: str,
    cwd: str | Path,
    *,
    timeout: int = 120,
) -> dict[str, Any]:
    """Run a deterministic shell verification command silently across Windows/macOS/Linux."""
    t0 = time.monotonic()
    try:
        res = subprocess.run(
            cmd,
            shell=True,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            **hidden_subprocess_kwargs(),
        )
        elapsed_s = round(max(0.0, time.monotonic() - t0), 3)
        return {
            "command": cmd,
            "exit_code": int(res.returncode),
            "passed": res.returncode == 0,
            "stdout_tail": (res.stdout or "")[-4000:],
            "stderr_tail": (res.stderr or "")[-4000:],
            "duration_ms": int(elapsed_s * 1000),
            "elapsed_s": elapsed_s,
        }
    except subprocess.TimeoutExpired as exc:
        elapsed_s = round(max(0.0, time.monotonic() - t0), 3)
        raw_out = exc.stdout
        if isinstance(raw_out, bytes):
            out_str = raw_out.decode("utf-8", errors="replace")
        else:
            out_str = str(raw_out or "")
        return {
            "command": cmd,
            "exit_code": -1,
            "passed": False,
            "stdout_tail": out_str[-2000:],
            "stderr_tail": f"Verification command timed out after {timeout}s.",
            "duration_ms": int(elapsed_s * 1000),
            "elapsed_s": elapsed_s,
        }
    except OSError as exc:
        elapsed_s = round(max(0.0, time.monotonic() - t0), 3)
        return {
            "command": cmd,
            "exit_code": -1,
            "passed": False,
            "stdout_tail": "",
            "stderr_tail": f"Failed to execute verification command: {exc}",
            "duration_ms": int(elapsed_s * 1000),
            "elapsed_s": elapsed_s,
        }


def _normalize_copy_files(
    copy_files: list[str] | None = None,
    copy_env: list[str] | str | bool | None = None,
) -> list[str] | None:
    if copy_files is None and copy_env is None:
        return None
    items: list[str] = [str(x).strip() for x in (copy_files or []) if str(x).strip()]
    if isinstance(copy_env, bool):
        if copy_env:
            items.append(".env")
    elif isinstance(copy_env, str):
        if copy_env.strip():
            items.append(copy_env.strip())
    elif isinstance(copy_env, (list, tuple)):
        items.extend(str(x).strip() for x in copy_env if str(x).strip())
    return list(dict.fromkeys(items))


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the first valid JSON object from fenced or raw LLM output."""
    if not text or not text.strip():
        return None
    m = _JSON_FENCE_RE.search(text)
    if m:
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    raw = text.strip()
    if raw.startswith("{") and raw.endswith("}"):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    # Attempt outermost balanced brace extraction as fallback
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(raw[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


def _extract_markdown_sections(text: str) -> dict[str, str]:
    """Parse ``## Heading`` sections from markdown output into lowercase-keyed blocks."""
    sections: dict[str, list[str]] = {}
    current = "_preamble"
    sections[current] = []
    for line in (text or "").splitlines():
        hm = re.match(r"^\s*#{1,4}\s+(.+?)\s*$", line)
        if hm:
            current = hm.group(1).strip().lower()
            sections.setdefault(current, [])
        else:
            sections.setdefault(current, []).append(line)
    return {k: "\n".join(v).strip() for k, v in sections.items()}


def _section_to_bullets(block: str) -> list[str]:
    out: list[str] = []
    for raw_line in (block or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        cleaned = re.sub(r"^(?:[-*+]|\d+\.)\s+", "", line).strip()
        if cleaned:
            out.append(cleaned)
    return out


def _coerce_str_list(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    if isinstance(val, str) and val.strip():
        return _section_to_bullets(val)
    return []


def _parse_council_verdict(
    judge_text: str,
    valid_labels: list[str],
    revealed_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Parse structured JSON or markdown council judge output and attach revealed identities."""
    label_lookup = {lbl.lower(): lbl for lbl in valid_labels}
    parsed_json = _extract_json_object(judge_text)

    winner: str | None = None
    ranking: list[dict[str, Any]] = []
    consensus: list[str] = []
    disagreements: list[str] = []
    risks: list[str] = []
    flaws: list[str] = []
    synthesized_plan = ""

    def _norm_label(raw_val: Any) -> str | None:
        s = str(raw_val or "").strip()
        if not s:
            return None
        if s.lower() in label_lookup:
            return label_lookup[s.lower()]
        m = re.search(r"Proposal\s+[A-Z0-9]+", s, re.IGNORECASE)
        if m and m.group(0).lower() in label_lookup:
            return label_lookup[m.group(0).lower()]
        if len(s) == 1 and f"proposal {s.lower()}" in label_lookup:
            return label_lookup[f"proposal {s.lower()}"]
        return None

    def _enrich_rank_item(rank: int, label: str, rationale: str) -> dict[str, Any]:
        meta = revealed_map.get(label) or {}
        return {
            "rank": rank,
            "label": label,
            "rationale": rationale,
            "model": meta.get("model"),
            "resolved_model": meta.get("resolved_model"),
            "family": meta.get("family"),
            "family_label": meta.get("family_label"),
        }

    if isinstance(parsed_json, dict):
        winner = _norm_label(parsed_json.get("winner"))
        raw_ranking = parsed_json.get("ranking")
        if isinstance(raw_ranking, list):
            for idx, item in enumerate(raw_ranking, 1):
                if isinstance(item, dict):
                    lbl = _norm_label(item.get("label") or item.get("proposal") or item.get("name"))
                    if lbl:
                        rationale = str(
                            item.get("rationale")
                            or item.get("reason")
                            or item.get("justification")
                            or ""
                        ).strip()
                        ranking.append(_enrich_rank_item(int(item.get("rank") or idx), lbl, rationale))
                elif isinstance(item, str):
                    lbl = _norm_label(item)
                    if lbl:
                        ranking.append(_enrich_rank_item(idx, lbl, item))
        consensus = _coerce_str_list(parsed_json.get("consensus"))
        disagreements = _coerce_str_list(parsed_json.get("disagreements"))
        risks = _coerce_str_list(parsed_json.get("risks"))
        flaws = _coerce_str_list(parsed_json.get("flaws"))
        synthesized_plan = str(
            parsed_json.get("synthesized_plan")
            or parsed_json.get("synthesis")
            or parsed_json.get("hybrid_synthesis")
            or ""
        ).strip()

    # Markdown fallback for any fields not supplied by JSON
    sections = _extract_markdown_sections(judge_text)
    if winner is None:
        wm = _PROPOSAL_WINNER_RE.search(judge_text or "")
        if wm:
            winner = _norm_label(wm.group(1))

    if not ranking:
        rank_block = next(
            (v for k, v in sections.items() if "ranking" in k),
            "",
        )
        seen_r: set[str] = set()
        for line in _section_to_bullets(rank_block):
            lbl = _norm_label(line)
            if lbl and lbl not in seen_r:
                seen_r.add(lbl)
                rationale = re.sub(
                    rf"^\**{re.escape(lbl)}\**\s*[-–—:]?\s*",
                    "",
                    line,
                    flags=re.IGNORECASE,
                ).strip()
                ranking.append(_enrich_rank_item(len(ranking) + 1, lbl, rationale))

    if not consensus:
        c_block = next((v for k, v in sections.items() if "consensus" in k), "")
        consensus = _section_to_bullets(c_block)
    if not disagreements:
        d_block = next((v for k, v in sections.items() if "disagreement" in k), "")
        disagreements = _section_to_bullets(d_block)
    if not risks:
        r_block = next((v for k, v in sections.items() if "risk" in k), "")
        risks = _section_to_bullets(r_block)
    if not flaws:
        f_block = next((v for k, v in sections.items() if "flaw" in k or "blind spot" in k), "")
        flaws = _section_to_bullets(f_block)
    if not synthesized_plan:
        s_block = next(
            (v for k, v in sections.items() if "synthesis" in k or "synthesized" in k),
            "",
        )
        synthesized_plan = s_block or (judge_text or "").strip()

    if winner is None and ranking:
        winner = ranking[0]["label"]
    if winner is None and valid_labels:
        # Only fall back to first non-empty proposal if judge actually responded
        if (judge_text or "").strip():
            winner = next(
                (lbl for lbl in valid_labels if revealed_map.get(lbl, {}).get("status") == "idle"),
                valid_labels[0],
            )
    if not ranking and valid_labels:
        ordered_labels = ([winner] if winner in valid_labels else []) + [
            lbl for lbl in valid_labels if lbl != winner
        ]
        ranking = [
            _enrich_rank_item(idx, lbl, "Winner selected by Red-Team Judge." if idx == 1 else "Ranked proposal.")
            for idx, lbl in enumerate(ordered_labels, 1)
        ]

    return {
        "winner": winner,
        "ranking": ranking,
        "consensus": consensus,
        "disagreements": disagreements,
        "risks": risks,
        "flaws": flaws,
        "synthesized_plan": synthesized_plan,
    }


def _parse_race_verdict(
    judge_text: str,
    valid_labels: list[str],
    candidate_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Parse ``WINNER: Candidate <X>`` (or ``NONE``) and ranked scorecard from race judge."""
    label_lookup = {lbl.lower(): lbl for lbl in valid_labels}
    winner: str | None = None
    m = _CANDIDATE_WINNER_RE.search(judge_text or "")
    if m:
        raw = m.group(1).strip()
        if raw.upper() != "NONE" and raw.lower() in label_lookup:
            winner = label_lookup[raw.lower()]

    sections = _extract_markdown_sections(judge_text)
    score_block = next(
        (v for k, v in sections.items() if "scorecard" in k or "ranking" in k),
        "",
    )
    ranking: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line in _section_to_bullets(score_block):
        cm = re.search(r"Candidate\s+[A-Z0-9]+", line, re.IGNORECASE)
        if cm:
            key = label_lookup.get(cm.group(0).lower())
            if key and key not in seen:
                seen.add(key)
                cmeta = candidate_map.get(key) or {}
                rationale = re.sub(
                    rf"^\**{re.escape(key)}\**\s*[-–—:]?\s*",
                    "",
                    line,
                    flags=re.IGNORECASE,
                ).strip()
                ranking.append(
                    {
                        "rank": len(ranking) + 1,
                        "label": key,
                        "rationale": rationale,
                        "model": cmeta.get("model"),
                        "family": cmeta.get("family"),
                        "family_label": cmeta.get("family_label"),
                        "verify_passed": (cmeta.get("verify") or {}).get("passed")
                        if cmeta.get("verify")
                        else None,
                    }
                )

    if not ranking:
        ordered = ([winner] if winner in valid_labels else []) + [
            lbl for lbl in valid_labels if lbl != winner
        ]
        for idx, lbl in enumerate(ordered, 1):
            cmeta = candidate_map.get(lbl) or {}
            ranking.append(
                {
                    "rank": idx,
                    "label": lbl,
                    "rationale": "Selected winner." if lbl == winner else "Competing candidate.",
                    "model": cmeta.get("model"),
                    "family": cmeta.get("family"),
                    "family_label": cmeta.get("family_label"),
                    "verify_passed": (cmeta.get("verify") or {}).get("passed")
                    if cmeta.get("verify")
                    else None,
                }
            )

    return {"winner": winner, "ranking": ranking}


def _parse_verifier_findings(audit_text: str) -> dict[str, Any]:
    """Parse ``VERDICT: PASS|FAIL`` and tagged ``[BLOCKER]/[MAJOR]/[MINOR]`` findings."""
    vm = _VERDICT_RE.search(audit_text or "")
    verdict = vm.group(1).upper() if vm else "FAIL"

    findings: list[dict[str, str]] = []
    counts: dict[str, int] = {"BLOCKER": 0, "MAJOR": 0, "MINOR": 0}
    for line in (audit_text or "").splitlines():
        fm = _FINDING_RE.match(line)
        if not fm:
            continue
        sev = fm.group(1).upper()
        msg = fm.group(2).strip()
        if sev in counts and msg:
            counts[sev] += 1
            findings.append({"severity": sev, "message": msg})

    if counts["BLOCKER"] > 0:
        verdict = "FAIL"

    return {
        "verdict": verdict,
        "findings": findings,
        "counts": counts,
    }


def _extract_peer_mentions(
    text: str,
    self_name: str,
    valid_names: set[str],
) -> tuple[list[str], bool]:
    """Return ``(ordered_target_names, said_done)`` parsed from non-code ``@mentions``."""
    lower_map = {n.lower(): n for n in valid_names if n.lower() != self_name.lower()}
    stripped = _FENCED_CODE_RE.sub(" ", text or "")
    stripped = _INLINE_CODE_RE.sub(" ", stripped)
    raw_tags = _MENTION_RE.findall(stripped)
    ordered: list[str] = []
    seen: set[str] = set()
    for tag in raw_tags:
        low = tag.lower()
        if low == "all":
            for n in sorted(lower_map.values()):
                if n not in seen:
                    seen.add(n)
                    ordered.append(n)
        elif low in lower_map:
            canon = lower_map[low]
            if canon not in seen:
                seen.add(canon)
                ordered.append(canon)
    said_done = "[done]" in stripped.lower() or any(t.lower() == "coordinator" for t in raw_tags)
    return ordered, said_done


# ── Topology 1: Cross-Family Blind Council ───────────────────────────────────


def run_council(
    question: str,
    *,
    runner: FlockRunner | None = None,
    backend: str | None = None,
    preset: str = "balanced",
    models: list[str] | None = None,
    proposers: list[str] | None = None,
    judge: str | None = None,
    cwd: str | None = None,
    visible: bool = False,
    allow_tools: bool = False,
    ephemeral: bool = True,
    shuffle: bool = True,
    shuffle_seed: int | None = None,
    max_turns: int | None = None,
    timeout_seconds: float = 300.0,
) -> dict[str, Any]:
    """Run parallel cross-family proposals, blind anonymization, and an independent Red-Team Judge.

    Model and provider identities are stripped from proposals before judging and revealed
    in ``model_map`` only after the judge renders its structured verdict.
    """
    if not question or not str(question).strip():
        raise ValueError("Council question must be non-empty.")

    preset_key = (preset or "balanced").strip().lower()
    if preset_key not in VALID_PRESETS:
        raise ValueError(
            f"Unknown council preset {preset!r}. Expected one of: {', '.join(VALID_PRESETS)}."
        )

    t0 = time.monotonic()
    r = _ensure_runner(runner, backend=backend)
    catalog = _effective_catalog(r)

    panel = pick_cross_family_panel(
        preset=preset_key,
        catalog=catalog,
        config=r.config,
        mock=r.is_mock,
    )
    explicit_specs = models if models else proposers
    raw_specs = (
        [str(s).strip() for s in explicit_specs if str(s).strip()]
        if explicit_specs
        else [p["model"] for p in panel["proposers"]]
    )
    if not raw_specs:
        raise ValueError("Council requires at least one proposer model or role.")

    proposer_prompt = (
        f"{question.strip()}\n\n"
        "Respond concisely and rigorously using these exact sections:\n"
        "## Proposed Solution\n"
        "## Implementation Steps\n"
        "## Key Assumptions\n"
        "## Risks & Edge Cases"
    )
    proposer_toolsets = ["hermes-acp"] if allow_tools else None

    warnings: list[str] = []
    tasks: list[dict[str, Any]] = []
    proposer_models: list[str] = []
    roster_meta: list[dict[str, Any]] = []

    for idx, spec in enumerate(raw_specs, 1):
        model, prof, role_name = resolve_model_or_role(
            spec,
            catalog=catalog,
            config=r.config,
            mock=r.is_mock,
        )
        assert model is not None
        fam = _resolve_family(model, catalog, r.config)
        proposer_models.append(model)
        warn = check_prompt_budget(model, proposer_prompt, catalog=catalog, config=r.config)
        if warn:
            warnings.append(warn)
        w_name = f"council-p{idx}-{re.sub(r'[^a-zA-Z0-9_-]+', '-', model)[:24].strip('-')}"
        roster_meta.append(
            {
                "name": w_name,
                "role": role_name or "proposer",
                "model": model,
                "family": fam,
                "family_label": get_family_label(fam),
                "profile": prof,
            }
        )
        tasks.append(
            {
                "name": w_name,
                "role": role_name,
                "model": model,
                "profile": prof,
                "prompt": proposer_prompt,
                "toolsets": proposer_toolsets,
                "max_turns": max_turns,
                "title": f"Council Proposer ({role_name or model})",
            }
        )

    t_prop = time.monotonic()
    sw = r.dispatch_swarm(
        title=f"Council ({preset_key})",
        tasks=tasks,
        mode="council",
        preset=preset_key,
        goal=question.strip(),
        default_cwd=cwd,
        visible=visible,
        ephemeral=False,
        wait=True,
        timeout_seconds=timeout_seconds,
    )
    proposers_ms = int((time.monotonic() - t_prop) * 1000)
    swarm_id = sw["swarm_id"]
    r.registry.update_swarm(
        swarm_id,
        mode="council",
        preset=preset_key,
        status="running",
        roster=roster_meta,
    )
    r.live_store.upsert_run(
        swarm_id,
        {
            "swarm_id": swarm_id,
            "mode": "council",
            "title": f"Council ({preset_key})",
            "preset": preset_key,
            "goal": question.strip(),
            "status": "running",
            "backend": r.backend,
            "roster": roster_meta,
            "finished_at": None,
        },
    )
    r.live_store.record_timing(swarm_id, "proposers_ms", proposers_ms)

    completed_raw = list(sw.get("completed") or [])
    still_running = list(sw.get("still_running") or [])
    tracked_wids = [w["worker_id"] for w in [*completed_raw, *still_running] if w.get("worker_id")]

    ordered_proposers = _deterministic_order(
        completed_raw,
        seed_material=f"{question.strip()}|{'|'.join(proposer_models)}",
        shuffle=shuffle,
        shuffle_seed=shuffle_seed,
    )

    # Collect all identity tokens across proposers for strict blind redaction
    identity_tokens: list[str] = []
    for w in ordered_proposers:
        for field_k in ("requested_model", "resolved_model", "provider", "family", "family_label", "name"):
            val = w.get(field_k)
            if val:
                identity_tokens.append(str(val))

    anonymized_map: dict[str, dict[str, Any]] = {}
    revealed_model_map: dict[str, dict[str, Any]] = {}
    proposal_blocks: list[str] = []
    valid_labels: list[str] = []

    for idx, w in enumerate(ordered_proposers):
        label = f"Proposal {_label_letter(idx)}"
        valid_labels.append(label)
        req_model = str(w.get("requested_model") or "unknown")
        res_model = str(w.get("resolved_model") or req_model)
        fam = str(w.get("family") or _resolve_family(req_model, catalog, r.config))
        fam_label = get_family_label(fam)
        raw_text = (w.get("last_response") or "").strip()
        err = w.get("last_error")
        clean_text = _anonymize_text(raw_text, extra_tokens=identity_tokens) if raw_text else ""

        anonymized_map[label] = {
            "worker_id": w.get("worker_id"),
            "name": w.get("name"),
            "model": req_model,
            "resolved_model": res_model,
            "family": fam,
            "family_label": fam_label,
            "profile": w.get("profile"),
            "status": w.get("status"),
            "session_id": w.get("session_id"),
            "duration_ms": w.get("duration_ms"),
            "tokens": w.get("tokens") or {},
            "response": raw_text,
            "anonymized_response": clean_text,
            "error": err,
        }
        revealed_model_map[label] = {
            "worker_id": w.get("worker_id"),
            "model": req_model,
            "resolved_model": res_model,
            "family": fam,
            "family_label": fam_label,
            "profile": w.get("profile"),
            "status": w.get("status"),
            "duration_ms": w.get("duration_ms"),
        }
        if clean_text:
            proposal_blocks.append(f"### {label}\n{clean_text}")
        else:
            proposal_blocks.append(f"### {label}\n[FAILED/EMPTY: {err or 'no output'}]")

    # Resolve cross-family Red-Team Judge
    if judge:
        judge_model, judge_profile, _ = resolve_model_or_role(
            judge,
            catalog=catalog,
            config=r.config,
            mock=r.is_mock,
        )
        assert judge_model is not None
    else:
        judge_model, judge_profile = pick_cross_family_verifier(
            proposer_models,
            catalog=catalog,
            config=r.config,
            fast=(preset_key == "fast"),
            mock=r.is_mock,
        )
    judge_family = _resolve_family(judge_model, catalog, r.config)
    judge_family_label = get_family_label(judge_family)

    roster_meta.append(
        {
            "name": f"council-judge-{judge_model}",
            "role": "redteam",
            "model": judge_model,
            "family": judge_family,
            "family_label": judge_family_label,
            "profile": judge_profile,
        }
    )
    r.live_store.update_run(swarm_id, roster=roster_meta)

    _post_board(
        r,
        swarm_id,
        sender="coordinator",
        to="all",
        kind="phase",
        text=(
            f"Anonymized {len(valid_labels)} proposals ({', '.join(valid_labels)}); "
            f"dispatching cross-family Red-Team Judge ({judge_model} / {judge_family_label})."
        ),
    )

    judge_result: dict[str, Any] = {
        "status": "skipped",
        "model": judge_model,
        "family": judge_family,
        "family_label": judge_family_label,
        "error": "No valid proposals to judge.",
    }
    parsed_verdict: dict[str, Any] = {
        "winner": None,
        "ranking": [],
        "consensus": [],
        "disagreements": [],
        "risks": [],
        "flaws": [],
        "synthesized_plan": "",
    }
    judge_prompt = ""

    if any(v["response"] for v in anonymized_map.values()):
        judge_prompt = (
            "You are an independent Red-Team Judge evaluating blind, anonymized engineering proposals.\n"
            "Model and provider identities have been redacted. Do NOT invoke external tools; evaluate strictly "
            "from the question and proposals below.\n\n"
            f"ORIGINAL QUESTION:\n{question.strip()}\n\n"
            "ANONYMIZED PROPOSALS:\n"
            + "\n\n---\n\n".join(proposal_blocks)
            + "\n\n---\n\n"
            "Return a single JSON object (inside a ```json fenced block) with EXACT keys:\n"
            '{\n'
            '  "winner": "Proposal A",\n'
            '  "ranking": [{"rank": 1, "label": "Proposal A", "rationale": "1-sentence justification"}],\n'
            '  "consensus": ["Shared design points across proposals"],\n'
            '  "disagreements": ["Key architectural trade-offs or tensions"],\n'
            '  "risks": ["Concrete bugs, edge cases, or operational hazards"],\n'
            '  "synthesized_plan": "Final superior hybrid engineering plan fixing all exposed flaws"\n'
            "}\n"
        )
        warn = check_prompt_budget(judge_model, judge_prompt, catalog=catalog, config=r.config)
        if warn:
            warnings.append(warn)

        t_judge = time.monotonic()
        j_res = r.spawn_worker(
            prompt=judge_prompt,
            name=f"council-judge-{re.sub(r'[^a-zA-Z0-9_-]+', '-', judge_model)[:24].strip('-')}",
            role="redteam",
            model=judge_model,
            profile=judge_profile,
            cwd=cwd,
            visible=visible,
            max_turns=max_turns,
            swarm_id=swarm_id,
            title=f"Council Red-Team Judge ({judge_model})",
            ephemeral=False,
            wait=True,
            timeout_seconds=timeout_seconds,
        )
        judge_ms = int((time.monotonic() - t_judge) * 1000)
        r.live_store.record_timing(swarm_id, "judge_ms", judge_ms)

        jw = j_res["worker"]
        tracked_wids.append(jw["worker_id"])
        judge_text = (jw.get("last_response") or "").strip()
        parsed_verdict = _parse_council_verdict(judge_text, valid_labels, revealed_model_map)

        judge_result = {
            "worker_id": jw["worker_id"],
            "model": jw.get("requested_model") or judge_model,
            "resolved_model": jw.get("resolved_model") or judge_model,
            "family": judge_family,
            "family_label": judge_family_label,
            "profile": jw.get("profile") or judge_profile,
            "status": jw.get("status"),
            "session_id": jw.get("session_id"),
            "duration_ms": jw.get("duration_ms"),
            "tokens": jw.get("tokens") or {},
            "verdict_and_synthesis": judge_text,
            "error": jw.get("last_error"),
        }

    winner_label = parsed_verdict["winner"]
    winner_meta = revealed_model_map.get(winner_label) if winner_label else None
    elapsed_s = round(max(0.0, time.monotonic() - t0), 3)

    verdict_record = {
        "kind": "council",
        "status": "WINNER" if winner_label else "COMPLETED",
        "winner_label": winner_label,
        "winner_model": winner_meta["model"] if winner_meta else None,
        "winner_family": winner_meta["family"] if winner_meta else None,
        "judge_model": judge_model,
        "judge_family": judge_family,
        "ranking": parsed_verdict["ranking"],
        "consensus": parsed_verdict["consensus"],
        "disagreements": parsed_verdict["disagreements"],
        "risks": parsed_verdict["risks"],
        "synthesized_plan": parsed_verdict["synthesized_plan"],
        "model_map": revealed_model_map,
        "summary": parsed_verdict["synthesized_plan"][:800],
        "findings": [],
        "merge_command": None,
    }
    r.live_store.record_verdict(swarm_id, verdict_record)
    r.live_store.record_timing(swarm_id, "total_ms", int(elapsed_s * 1000))

    if winner_label and winner_meta:
        _post_board(
            r,
            swarm_id,
            sender="coordinator",
            to="all",
            kind="verdict",
            text=(
                f"Council verdict: {winner_label} revealed as {winner_meta['model']} "
                f"({winner_meta['family_label']}), judged by {judge_model} ({judge_family_label})."
            ),
        )

    final_summary = {
        "question": question.strip(),
        "winner": winner_label,
        "winner_model": winner_meta["model"] if winner_meta else None,
        "winner_family": winner_meta["family"] if winner_meta else None,
        "ranking": parsed_verdict["ranking"],
        "consensus": parsed_verdict["consensus"],
        "disagreements": parsed_verdict["disagreements"],
        "risks": parsed_verdict["risks"],
        "synthesized_plan": parsed_verdict["synthesized_plan"],
        "model_map": revealed_model_map,
        "judge": judge_result,
    }
    r.registry.update_swarm(
        swarm_id,
        worker_ids=tracked_wids,
        status="completed",
        summary=final_summary,
    )
    r.live_store.update_run(
        swarm_id,
        status="completed",
        finished_at=time.time(),
        elapsed_s=elapsed_s,
        summary=final_summary,
    )

    cleanup_res = None
    if ephemeral and tracked_wids:
        cleanup_res = r.delete_workers_with_retry(tracked_wids, cleanup_worktree=False)

    return {
        "mode": "council",
        "preset": preset_key,
        "swarm_id": swarm_id,
        "run_id": swarm_id,
        "backend": r.backend,
        "question": question.strip(),
        "winner": winner_label,
        "winner_model": winner_meta["model"] if winner_meta else None,
        "winner_family": winner_meta["family"] if winner_meta else None,
        "ranking": parsed_verdict["ranking"],
        "consensus": parsed_verdict["consensus"],
        "disagreements": parsed_verdict["disagreements"],
        "risks": parsed_verdict["risks"],
        "flaws": parsed_verdict["flaws"],
        "synthesized_plan": parsed_verdict["synthesized_plan"],
        "model_map": revealed_model_map,
        "anonymized_map": anonymized_map,
        "judge": judge_result,
        "judge_prompt_anonymized": bool(judge_prompt),
        "warnings": warnings,
        "board": r.registry.read_board(swarm_id),
        "elapsed_s": elapsed_s,
        "ephemeral": ephemeral,
        "cleanup": cleanup_res,
    }


# ── Topology 2: Isolated Git-Worktree Competitive Code Race ──────────────────


def run_code_race(
    prompt: str,
    *,
    repo_dir: str | Path,
    runner: FlockRunner | None = None,
    backend: str | None = None,
    racers: list[str] | None = None,
    preset: str = "balanced",
    judge: str | None = None,
    verify_cmd: str | None = None,
    verify_timeout: int = 120,
    symlink_deps: list[str] | None = None,
    copy_env: list[str] | str | bool | None = None,
    copy_files: list[str] | None = None,
    auto_merge: bool = False,
    merge_strategy: str = "merge",
    cleanup_losers: bool = False,
    visible: bool = False,
    ephemeral: bool = True,
    shuffle: bool = True,
    shuffle_seed: int | None = None,
    max_turns: int | None = None,
    timeout_seconds: float = 600.0,
) -> dict[str, Any]:
    """Run Best-of-N competitive coding in isolated git worktrees, verify, judge, and optionally merge."""
    if not prompt or not str(prompt).strip():
        raise ValueError("Race prompt must be non-empty.")

    repo_path = Path(repo_dir).expanduser().resolve()
    if not repo_path.is_dir():
        raise ValueError(f"Repository directory does not exist: {repo_path}")

    preset_key = (preset or "balanced").strip().lower()
    if preset_key not in VALID_PRESETS:
        raise ValueError(
            f"Unknown race preset {preset!r}. Expected one of: {', '.join(VALID_PRESETS)}."
        )

    t0 = time.monotonic()
    r = _ensure_runner(runner, backend=backend)
    catalog = _effective_catalog(r)

    panel = pick_cross_family_panel(
        preset=preset_key,
        proposer_count=_RACE_PRESET_COUNTS[preset_key],
        catalog=catalog,
        config=r.config,
        mock=r.is_mock,
    )
    raw_racers = (
        [str(s).strip() for s in racers if str(s).strip()]
        if racers
        else [p["model"] for p in panel["proposers"]]
    )
    if not raw_racers:
        raise ValueError("Code race requires at least one racer model or role.")

    eff_copy_files = _normalize_copy_files(copy_files=copy_files, copy_env=copy_env)
    warnings: list[str] = []
    tasks: list[dict[str, Any]] = []
    racer_models: list[str] = []
    roster_meta: list[dict[str, Any]] = []

    for idx, spec in enumerate(raw_racers, 1):
        model, prof, role_name = resolve_model_or_role(
            spec,
            catalog=catalog,
            config=r.config,
            mock=r.is_mock,
        )
        assert model is not None
        fam = _resolve_family(model, catalog, r.config)
        racer_models.append(model)
        warn = check_prompt_budget(model, prompt, catalog=catalog, config=r.config)
        if warn:
            warnings.append(warn)
        w_name = f"race-c{idx}-{re.sub(r'[^a-zA-Z0-9_-]+', '-', model)[:24].strip('-')}"
        roster_meta.append(
            {
                "name": w_name,
                "role": role_name or "builder",
                "model": model,
                "family": fam,
                "family_label": get_family_label(fam),
                "profile": prof,
                "worktree": True,
            }
        )
        tasks.append(
            {
                "name": w_name,
                "role": role_name or "builder",
                "model": model,
                "profile": prof,
                "cwd": str(repo_path),
                "worktree": True,
                "symlink_deps": symlink_deps,
                "copy_files": eff_copy_files,
                "prompt": prompt.strip(),
                "toolsets": ["hermes-acp"],
                "max_turns": max_turns,
                "title": f"Race Candidate ({role_name or model})",
            }
        )

    t_race = time.monotonic()
    sw = r.dispatch_swarm(
        title=f"Code Race ({preset_key})",
        tasks=tasks,
        mode="race",
        preset=preset_key,
        goal=prompt.strip(),
        default_cwd=str(repo_path),
        symlink_deps=symlink_deps,
        copy_files=eff_copy_files,
        visible=visible,
        ephemeral=False,
        wait=True,
        timeout_seconds=timeout_seconds,
    )
    racers_ms = int((time.monotonic() - t_race) * 1000)
    swarm_id = sw["swarm_id"]

    r.registry.update_swarm(
        swarm_id,
        mode="race",
        preset=preset_key,
        status="running",
        roster=roster_meta,
    )
    r.live_store.upsert_run(
        swarm_id,
        {
            "swarm_id": swarm_id,
            "mode": "race",
            "title": f"Code Race ({preset_key})",
            "preset": preset_key,
            "goal": prompt.strip(),
            "status": "running",
            "backend": r.backend,
            "roster": roster_meta,
            "finished_at": None,
        },
    )
    r.live_store.record_timing(swarm_id, "racers_ms", racers_ms)

    completed_raw = list(sw.get("completed") or [])
    still_running = list(sw.get("still_running") or [])
    tracked_wids = [w["worker_id"] for w in [*completed_raw, *still_running] if w.get("worker_id")]

    ordered_racers = _deterministic_order(
        completed_raw,
        seed_material=f"{prompt.strip()}|{repo_path}|{'|'.join(racer_models)}",
        shuffle=shuffle,
        shuffle_seed=shuffle_seed,
    )

    identity_tokens: list[str] = []
    for w in ordered_racers:
        for field_k in ("requested_model", "resolved_model", "provider", "family", "family_label"):
            val = w.get(field_k)
            if val:
                identity_tokens.append(str(val))

    t_verify = time.monotonic()
    candidate_map: dict[str, dict[str, Any]] = {}
    revealed_model_map: dict[str, dict[str, Any]] = {}
    judge_blocks: list[str] = []
    valid_labels: list[str] = []

    for idx, w in enumerate(ordered_racers):
        label = f"Candidate {_label_letter(idx)}"
        valid_labels.append(label)
        wid = str(w.get("worker_id") or "")
        w_name = str(w.get("name") or wid)
        req_model = str(w.get("requested_model") or "unknown")
        res_model = str(w.get("resolved_model") or req_model)
        fam = str(w.get("family") or _resolve_family(req_model, catalog, r.config))
        fam_label = get_family_label(fam)
        wt_path = str(w.get("worktree_path") or w.get("cwd") or "")
        base_sha = w.get("worktree_base_sha")
        ignore_ut = [*(w.get("hydrated_symlinks") or []), *(w.get("copied_files") or [])]

        wt_diff = (
            inspect_worktree(
                wt_path,
                base_sha=base_sha,
                max_diff_chars=12000,
                ignore_untracked=ignore_ut,
            )
            if wt_path
            else None
        )
        diff_dict = wt_diff.to_dict() if wt_diff else {"exists": False}
        combined_diff = wt_diff.combined_diff if wt_diff else ""

        verify_res = (
            run_verify_cmd(verify_cmd, wt_path, timeout=verify_timeout)
            if (verify_cmd and wt_path and Path(wt_path).is_dir())
            else None
        )

        # Emit rich diff & verification telemetry live to LiveTelemetryStore
        r.live_store.record_diff(
            swarm_id,
            label,
            {
                "worker_id": wid,
                "name": w_name,
                "label": label,
                "model": req_model,
                "resolved_model": res_model,
                "family": fam,
                "family_label": fam_label,
                "branch": w.get("worktree_branch"),
                "worktree_path": w.get("worktree_path"),
                "base_sha": base_sha,
                "files_changed": wt_diff.files_changed if wt_diff else 0,
                "insertions": wt_diff.insertions if wt_diff else 0,
                "deletions": wt_diff.deletions if wt_diff else 0,
                "diff_stat": wt_diff.diff_stat if wt_diff else "",
                "diff_preview": combined_diff[:4000],
                "untracked_files": wt_diff.untracked_files if wt_diff else [],
                "verify": verify_res,
            },
        )

        v_badge = (
            f"verify={'PASS' if verify_res['passed'] else 'FAIL'} (exit={verify_res['exit_code']}, {verify_res['elapsed_s']}s)"
            if verify_res
            else "verify=none"
        )
        stat_str = (
            f"+{wt_diff.insertions}/-{wt_diff.deletions} ({wt_diff.files_changed} files)"
            if wt_diff
            else "no diff"
        )
        _post_board(
            r,
            swarm_id,
            sender="coordinator",
            to="all",
            kind="diff",
            text=f"{label} ({w_name}): {stat_str} | {v_badge}",
            worker_id=wid,
        )

        candidate_map[label] = {
            "worker_id": wid,
            "name": w_name,
            "model": req_model,
            "resolved_model": res_model,
            "family": fam,
            "family_label": fam_label,
            "profile": w.get("profile"),
            "status": w.get("status"),
            "session_id": w.get("session_id"),
            "worktree_path": w.get("worktree_path"),
            "worktree_branch": w.get("worktree_branch"),
            "worktree_base_sha": base_sha,
            "repo_root": w.get("repo_root"),
            "files_changed": wt_diff.files_changed if wt_diff else 0,
            "insertions": wt_diff.insertions if wt_diff else 0,
            "deletions": wt_diff.deletions if wt_diff else 0,
            "worktree_info": diff_dict,
            "verify": verify_res,
            "diff_preview": combined_diff[:4000],
            "response": w.get("last_response") or "",
            "error": w.get("last_error"),
            "merge_command": f"hermes-flock merge {wid}",
        }
        revealed_model_map[label] = {
            "worker_id": wid,
            "name": w_name,
            "model": req_model,
            "resolved_model": res_model,
            "family": fam,
            "family_label": fam_label,
            "branch": w.get("worktree_branch"),
            "files_changed": wt_diff.files_changed if wt_diff else 0,
            "insertions": wt_diff.insertions if wt_diff else 0,
            "deletions": wt_diff.deletions if wt_diff else 0,
            "verify_passed": verify_res["passed"] if verify_res else None,
        }

        v_summary = (
            f"verify_cmd='{verify_cmd}' passed={verify_res['passed']} "
            f"exit={verify_res['exit_code']} elapsed_s={verify_res['elapsed_s']}\n"
            f"stdout_tail:\n{verify_res['stdout_tail']}\nstderr_tail:\n{verify_res['stderr_tail']}"
            if verify_res
            else "verify_cmd: (none)"
        )
        anon_diff = _anonymize_text(combined_diff[:8000], extra_tokens=identity_tokens)
        anon_summary = _anonymize_text((w.get("last_response") or "")[:2000], extra_tokens=identity_tokens)
        judge_blocks.append(
            f"### {label}\n"
            f"Worker status: {w.get('status')} (error={w.get('last_error')})\n"
            f"Diff stats: {stat_str}\n"
            f"{v_summary}\n\n"
            f"Git diff:\n{anon_diff or '(no git diff)'}\n\n"
            f"Summary:\n{anon_summary}"
        )

    verify_ms = int((time.monotonic() - t_verify) * 1000)
    r.live_store.record_timing(swarm_id, "verify_ms", verify_ms)

    # Independent cross-family Race Judge
    if judge:
        judge_model, judge_profile, _ = resolve_model_or_role(
            judge,
            catalog=catalog,
            config=r.config,
            mock=r.is_mock,
        )
        assert judge_model is not None
    else:
        judge_model, judge_profile = pick_cross_family_verifier(
            racer_models,
            catalog=catalog,
            config=r.config,
            fast=(preset_key == "fast"),
            mock=r.is_mock,
        )
    judge_family = _resolve_family(judge_model, catalog, r.config)
    judge_family_label = get_family_label(judge_family)

    roster_meta.append(
        {
            "name": f"race-judge-{judge_model}",
            "role": "verifier",
            "model": judge_model,
            "family": judge_family,
            "family_label": judge_family_label,
            "profile": judge_profile,
            "worktree": False,
        }
    )
    r.live_store.update_run(swarm_id, roster=roster_meta)

    judge_prompt = (
        "You are an independent Code Race Judge evaluating anonymized git patches and deterministic test outputs.\n"
        "Model and provider names have been redacted. Prioritize deterministic verification pass/fail, "
        "correctness, edge-case coverage, and patch cleanliness.\n\n"
        f"TASK:\n{prompt.strip()}\n\n"
        "CANDIDATES:\n"
        + "\n\n---\n\n".join(judge_blocks)
        + "\n\n---\n\n"
        "Start your answer with an exact line: `WINNER: Candidate <X>` (or `WINNER: NONE` if all candidates are unacceptable).\n"
        "Then provide:\n"
        "## Ranked Scorecard\n"
        "## Concrete Flaws\n"
        "## Merge Recommendations"
    )
    warn = check_prompt_budget(judge_model, judge_prompt, catalog=catalog, config=r.config)
    if warn:
        warnings.append(warn)

    t_judge = time.monotonic()
    j_res = r.spawn_worker(
        prompt=judge_prompt,
        name=f"race-judge-{re.sub(r'[^a-zA-Z0-9_-]+', '-', judge_model)[:24].strip('-')}",
        role="verifier",
        model=judge_model,
        profile=judge_profile,
        cwd=str(repo_path),
        visible=visible,
        max_turns=max_turns,
        swarm_id=swarm_id,
        title=f"Code Race Judge ({judge_model})",
        ephemeral=False,
        wait=True,
        timeout_seconds=timeout_seconds,
    )
    judge_ms = int((time.monotonic() - t_judge) * 1000)
    r.live_store.record_timing(swarm_id, "judge_ms", judge_ms)

    jw = j_res["worker"]
    tracked_wids.append(jw["worker_id"])
    judge_text = (jw.get("last_response") or "").strip()
    parsed_race = _parse_race_verdict(judge_text, valid_labels, candidate_map)
    winner_label = parsed_race["winner"]

    # Deterministic verify_cmd guardrail: warn if judge picked a failing candidate while another passed
    if winner_label and verify_cmd:
        win_verify = candidate_map[winner_label].get("verify")
        if win_verify and not win_verify["passed"]:
            passing = [
                lbl
                for lbl, c in candidate_map.items()
                if (c.get("verify") or {}).get("passed")
            ]
            if passing:
                warnings.append(
                    f"Judge selected {winner_label} despite failed verify_cmd; overriding to verified candidate {passing[0]}."
                )
                winner_label = passing[0]
            else:
                warnings.append(
                    f"All candidates failed verify_cmd; clearing winner ({winner_label})."
                )
                winner_label = None

    winner_info = candidate_map.get(winner_label) if winner_label else None
    merge_command = f"hermes-flock merge {winner_info['worker_id']}" if winner_info else None

    # Clean up losing worktrees if requested
    losers_cleaned: list[dict[str, Any]] = []
    if cleanup_losers and winner_label:
        for label, cinfo in candidate_map.items():
            if label != winner_label and cinfo.get("worktree_path") and cinfo.get("repo_root"):
                rm = remove_worktree(
                    cinfo["repo_root"],
                    cinfo["worktree_path"],
                    branch=cinfo.get("worktree_branch"),
                    delete_branch=True,
                )
                losers_cleaned.append({"candidate": label, **rm})

    judge_summary = {
        "worker_id": jw["worker_id"],
        "model": jw.get("requested_model") or judge_model,
        "resolved_model": jw.get("resolved_model") or judge_model,
        "family": judge_family,
        "family_label": judge_family_label,
        "profile": jw.get("profile") or judge_profile,
        "status": jw.get("status"),
        "duration_ms": jw.get("duration_ms"),
        "tokens": jw.get("tokens") or {},
        "verdict": judge_text,
        "error": jw.get("last_error"),
    }

    merge_outcome: dict[str, Any] | None = None
    if auto_merge and winner_info and winner_info.get("worker_id"):
        merge_outcome = merge_race_winner(
            winner_info["worker_id"],
            runner=r,
            strategy=merge_strategy,
            commit_message=f"feat(hermes-flock): merge winning race candidate {winner_label} ({winner_info['model']})",
            cleanup_after=cleanup_losers,
        )
        _post_board(
            r,
            swarm_id,
            sender="coordinator",
            to="all",
            kind="merge",
            text=(
                f"Auto-merge of {winner_label} ({winner_info['worktree_branch']}): "
                f"merged={merge_outcome['merged']} sha={merge_outcome.get('merged_sha')}"
                + (f" error={merge_outcome['error']}" if merge_outcome.get("error") else "")
            ),
            worker_id=winner_info["worker_id"],
        )

    elapsed_s = round(max(0.0, time.monotonic() - t0), 3)
    verdict_record = {
        "kind": "race",
        "status": "WINNER" if winner_label else "NONE",
        "winner_label": winner_label,
        "winner_model": winner_info["model"] if winner_info else None,
        "winner_family": winner_info["family"] if winner_info else None,
        "winner_branch": winner_info["worktree_branch"] if winner_info else None,
        "winner_worker_id": winner_info["worker_id"] if winner_info else None,
        "judge_model": judge_model,
        "judge_family": judge_family,
        "ranking": parsed_race["ranking"],
        "model_map": revealed_model_map,
        "summary": judge_text[:800],
        "findings": [],
        "merge_command": merge_command,
        "auto_merged": bool(merge_outcome and merge_outcome.get("merged")),
    }
    r.live_store.record_verdict(swarm_id, verdict_record)
    r.live_store.record_timing(swarm_id, "total_ms", int(elapsed_s * 1000))

    if winner_info:
        _post_board(
            r,
            swarm_id,
            sender="coordinator",
            to="all",
            kind="verdict",
            text=(
                f"Race winner: {winner_label} ({winner_info['model']} / {winner_info['family_label']}) "
                f"on branch {winner_info['worktree_branch']}. Merge with: `{merge_command}`"
            ),
            worker_id=winner_info["worker_id"],
        )
    else:
        _post_board(
            r,
            swarm_id,
            sender="coordinator",
            to="all",
            kind="verdict",
            text="Race completed with WINNER: NONE (no acceptable candidate).",
        )

    race_summary = {
        "repo_dir": str(repo_path),
        "winner_label": winner_label,
        "winner": winner_info,
        "merge_command": merge_command,
        "merge": merge_outcome,
        "candidates": candidate_map,
        "model_map": revealed_model_map,
        "judge": judge_summary,
    }
    r.registry.update_swarm(
        swarm_id,
        worker_ids=tracked_wids,
        status="completed",
        summary=race_summary,
    )
    r.live_store.update_run(
        swarm_id,
        status="completed",
        finished_at=time.time(),
        elapsed_s=elapsed_s,
        summary=race_summary,
    )

    cleanup_res = None
    if ephemeral and tracked_wids:
        # Never delete worktrees on ephemeral session cleanup so winning branches remain mergeable
        cleanup_res = r.delete_workers_with_retry(tracked_wids, cleanup_worktree=False)

    return {
        "mode": "race",
        "preset": preset_key,
        "swarm_id": swarm_id,
        "run_id": swarm_id,
        "backend": r.backend,
        "repo_dir": str(repo_path),
        "prompt": prompt.strip(),
        "winner_label": winner_label,
        "winner": winner_info,
        "winner_model": winner_info["model"] if winner_info else None,
        "winner_family": winner_info["family"] if winner_info else None,
        "winner_branch": winner_info["worktree_branch"] if winner_info else None,
        "winner_worktree_path": winner_info["worktree_path"] if winner_info else None,
        "merge_command": merge_command,
        "merge": merge_outcome,
        "ranking": parsed_race["ranking"],
        "candidates": candidate_map,
        "model_map": revealed_model_map,
        "judge": judge_summary,
        "losers_cleaned": losers_cleaned,
        "warnings": warnings,
        "board": r.registry.read_board(swarm_id),
        "elapsed_s": elapsed_s,
        "ephemeral": ephemeral,
        "cleanup": cleanup_res,
    }


def merge_race_winner(
    target: str,
    *,
    runner: FlockRunner | None = None,
    backend: str | None = None,
    strategy: str = "merge",
    commit_message: str | None = None,
    cleanup_after: bool = False,
) -> dict[str, Any]:
    """Merge a winning race candidate's worktree branch into its base repository.

    *target* may be a ``worker_id``, worker ``name``, or a race ``swarm_id`` (in which
    case the race's recorded winning candidate is automatically resolved). Works even
    after ephemeral session cleanup because worktree branches are preserved.
    """
    if not target or not str(target).strip():
        raise ValueError("Target worker_id, worker name, or race swarm_id must be non-empty.")

    r = _ensure_runner(runner, backend=backend)
    raw_target = str(target).strip()

    # Support passing a race swarm_id directly
    swarm = r.registry.get_swarm(raw_target)
    if swarm is not None:
        summary = swarm.get("summary") or {}
        winner = summary.get("winner")
        if isinstance(winner, dict) and winner.get("worker_id"):
            raw_target = str(winner["worker_id"])
        else:
            raise ValueError(f"Race swarm {target!r} has no winning candidate to merge.")

    worker = r.registry.find_worker(raw_target)
    if worker is None:
        # Also search deleted workers (e.g. after ephemeral=True race runs) by name or ID
        all_workers = r.registry.list_workers(include_deleted=True)
        matches = [
            w
            for w in all_workers
            if w.get("worker_id") == raw_target
            or w.get("name") == raw_target
            or w.get("worktree_branch") == raw_target
        ]
        if matches:
            matches.sort(key=lambda item: float(item.get("updated_at") or 0.0), reverse=True)
            worker = matches[0]

    if worker is None:
        raise KeyError(f"No worker or race swarm found matching {target!r}.")

    if not worker.get("worktree_branch") or not worker.get("repo_root"):
        raise ValueError(
            f"Worker {worker.get('name')} ({worker.get('worker_id')}) has no git worktree branch."
        )

    exclude = [*(worker.get("hydrated_symlinks") or []), *(worker.get("copied_files") or [])]
    merge_res = merge_worktree_branch(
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
    if merge_res.merged and cleanup_after:
        r.registry.update_worker(
            worker["worker_id"],
            worktree=False,
            worktree_path=None,
        )

    out = merge_res.to_dict()
    out["worker_id"] = worker["worker_id"]
    out["worker_name"] = worker.get("name")
    out["swarm_id"] = worker.get("swarm_id")
    return out


# ── Topology 3: Cross-Family Build-Verify Loop ───────────────────────────────


def run_build_verify(
    task: str,
    *,
    runner: FlockRunner | None = None,
    backend: str | None = None,
    cwd: str | None = None,
    builder: str = "builder",
    verifier: str | None = None,
    scout: bool | str = False,
    fast_verify: bool = False,
    enforce_cross_family: bool = True,
    worktree: bool = False,
    symlink_deps: list[str] | None = None,
    copy_files: list[str] | None = None,
    verify_cmd: str | None = None,
    verify_timeout: int = 120,
    max_fix_rounds: int = 1,
    require_vision: bool = False,
    visible: bool = False,
    ephemeral: bool = True,
    max_turns: int | None = None,
    timeout_seconds: float = 600.0,
) -> dict[str, Any]:
    """Execute Scout (optional) -> Builder -> deterministic checks -> Cross-Family Reviewer -> Fix loop."""
    if not task or not str(task).strip():
        raise ValueError("Task must be non-empty.")

    t0 = time.monotonic()
    r = _ensure_runner(runner, backend=backend)
    catalog = _effective_catalog(r)
    eff_cwd = str(Path(cwd).expanduser().resolve()) if cwd else str(Path.cwd().resolve())

    b_model, b_prof, b_role = resolve_model_or_role(
        builder,
        catalog=catalog,
        config=r.config,
        mock=r.is_mock,
    )
    assert b_model is not None
    b_family = _resolve_family(b_model, catalog, r.config)
    b_family_label = get_family_label(b_family)

    warnings: list[str] = []
    if verifier:
        v_model, v_prof, _ = resolve_model_or_role(
            verifier,
            catalog=catalog,
            config=r.config,
            mock=r.is_mock,
        )
        assert v_model is not None
        v_family = _resolve_family(v_model, catalog, r.config)
        if enforce_cross_family and v_family == b_family:
            alt_model, alt_prof = pick_cross_family_verifier(
                [b_model],
                catalog=catalog,
                config=r.config,
                fast=fast_verify,
                require_vision=require_vision,
                mock=r.is_mock,
            )
            alt_family = _resolve_family(alt_model, catalog, r.config)
            if alt_family != b_family:
                warnings.append(
                    f"Requested verifier {v_model!r} shares family '{b_family}' with builder {b_model!r}; "
                    f"enforced cross-family separation with {alt_model!r} ({alt_family})."
                )
                v_model, v_prof, v_family = alt_model, alt_prof, alt_family
    else:
        v_model, v_prof = pick_cross_family_verifier(
            [b_model],
            catalog=catalog,
            config=r.config,
            fast=fast_verify,
            require_vision=require_vision,
            mock=r.is_mock,
        )
        v_family = _resolve_family(v_model, catalog, r.config)

    v_family_label = get_family_label(v_family)
    cross_family_ok = v_family != b_family

    swarm_id = f"swarm-{uuid.uuid4().hex[:8]}"
    now = time.time()
    roster_meta: list[dict[str, Any]] = [
        {
            "name": f"bv-builder-{b_model}",
            "role": b_role or "builder",
            "model": b_model,
            "family": b_family,
            "family_label": b_family_label,
            "profile": b_prof,
            "worktree": worktree,
        },
        {
            "name": f"bv-verifier-{v_model}",
            "role": "verifier",
            "model": v_model,
            "family": v_family,
            "family_label": v_family_label,
            "profile": v_prof,
            "worktree": False,
        },
    ]

    r.registry.create_swarm(
        {
            "swarm_id": swarm_id,
            "title": f"Build-Verify ({b_model} -> {v_model})",
            "mode": "build_verify",
            "goal": task.strip(),
            "backend": r.backend,
            "status": "running",
            "created_at": now,
            "worker_ids": [],
            "roster": roster_meta,
        }
    )
    r.live_store.upsert_run(
        swarm_id,
        {
            "swarm_id": swarm_id,
            "mode": "build_verify",
            "title": f"Build-Verify ({b_model} -> {v_model})",
            "goal": task.strip(),
            "backend": r.backend,
            "status": "running",
            "created_at": now,
            "roster": roster_meta,
        },
    )
    _post_board(
        r,
        swarm_id,
        sender="coordinator",
        to="all",
        kind="swarm_init",
        text=(
            f"Build-Verify started: builder={b_model} ({b_family_label}), "
            f"verifier={v_model} ({v_family_label}, cross_family={cross_family_ok}). "
            f"Task: {task.strip()[:260]}"
        ),
    )

    tracked_wids: list[str] = []

    # Optional Stage 0: Scout
    scout_res: dict[str, Any] | None = None
    scout_context = ""
    if scout:
        scout_spec = scout.strip() if isinstance(scout, str) and scout.strip() else "scout"
        s_model, s_prof, _ = resolve_model_or_role(
            scout_spec,
            catalog=catalog,
            config=r.config,
            mock=r.is_mock,
        )
        assert s_model is not None
        s_family = _resolve_family(s_model, catalog, r.config)
        roster_meta.insert(
            0,
            {
                "name": f"bv-scout-{s_model}",
                "role": "scout",
                "model": s_model,
                "family": s_family,
                "family_label": get_family_label(s_family),
                "profile": s_prof,
                "worktree": False,
            },
        )
        r.live_store.update_run(swarm_id, roster=roster_meta)

        s_prompt = (
            f"Scout the repository/workspace for this task without modifying files:\n{task.strip()}\n\n"
            "Return concise bullet points: relevant file paths, key functions/classes, existing tests, and constraints."
        )
        t_scout = time.monotonic()
        sw_res = r.spawn_worker(
            prompt=s_prompt,
            name=f"bv-scout-{re.sub(r'[^a-zA-Z0-9_-]+', '-', s_model)[:24].strip('-')}",
            role="scout",
            model=s_model,
            profile=s_prof,
            cwd=eff_cwd,
            visible=visible,
            toolsets=["file"],
            max_turns=max_turns,
            swarm_id=swarm_id,
            title=f"Build-Verify Scout ({s_model})",
            ephemeral=False,
            wait=True,
            timeout_seconds=timeout_seconds,
        )
        r.live_store.record_timing(swarm_id, "scout_ms", int((time.monotonic() - t_scout) * 1000))
        sw = sw_res["worker"]
        tracked_wids.append(sw["worker_id"])
        scout_res = {
            "worker_id": sw["worker_id"],
            "model": sw.get("requested_model") or s_model,
            "family": s_family,
            "family_label": get_family_label(s_family),
            "profile": sw.get("profile"),
            "status": sw.get("status"),
            "summary": sw.get("last_response") or "",
            "error": sw.get("last_error"),
        }
        if scout_res["summary"]:
            scout_context = f"\n\n[SCOUT FINDINGS ({s_model})]:\n{scout_res['summary']}\n"

    # Stage 1: Build
    build_prompt = f"{task.strip()}{scout_context}"
    b_warn = check_prompt_budget(b_model, build_prompt, catalog=catalog, config=r.config)
    if b_warn:
        warnings.append(b_warn)

    t_build = time.monotonic()
    b_spawn = r.spawn_worker(
        prompt=build_prompt,
        name=f"bv-builder-{re.sub(r'[^a-zA-Z0-9_-]+', '-', b_model)[:24].strip('-')}",
        role=b_role or "builder",
        model=b_model,
        profile=b_prof,
        cwd=eff_cwd,
        worktree=worktree,
        symlink_deps=symlink_deps,
        copy_files=copy_files,
        visible=visible,
        toolsets=["hermes-acp"],
        max_turns=max_turns,
        swarm_id=swarm_id,
        title=f"Build-Verify Builder ({b_role or b_model})",
        ephemeral=False,
        wait=True,
        timeout_seconds=timeout_seconds,
    )
    r.live_store.record_timing(swarm_id, "build_ms", int((time.monotonic() - t_build) * 1000))
    bw = b_spawn["worker"]
    builder_wid = bw["worker_id"]
    tracked_wids.append(builder_wid)
    build_cwd = str(bw.get("worktree_path") or bw.get("cwd") or eff_cwd)

    rounds: list[dict[str, Any]] = []
    final_verdict = "FAIL"
    last_findings: list[dict[str, str]] = []
    last_counts: dict[str, int] = {"BLOCKER": 0, "MAJOR": 0, "MINOR": 0}
    fix_rounds_executed = 0
    total_allowed_rounds = max(0, int(max_fix_rounds)) + 1

    for round_num in range(1, total_allowed_rounds + 1):
        t_rnd = time.monotonic()
        verify_out = (
            run_verify_cmd(verify_cmd, build_cwd, timeout=verify_timeout)
            if verify_cmd
            else None
        )
        wt_diff = (
            inspect_worktree(
                build_cwd,
                base_sha=bw.get("worktree_base_sha"),
                max_diff_chars=12000,
                ignore_untracked=[*(bw.get("hydrated_symlinks") or []), *(bw.get("copied_files") or [])],
            )
            if _is_git_repo(build_cwd)
            else None
        )
        diff_txt = wt_diff.combined_diff if wt_diff else ""

        if wt_diff or verify_out:
            r.live_store.record_diff(
                swarm_id,
                f"round-{round_num}",
                {
                    "worker_id": builder_wid,
                    "label": f"Build Round {round_num}",
                    "model": b_model,
                    "family": b_family,
                    "family_label": b_family_label,
                    "branch": bw.get("worktree_branch"),
                    "files_changed": wt_diff.files_changed if wt_diff else 0,
                    "insertions": wt_diff.insertions if wt_diff else 0,
                    "deletions": wt_diff.deletions if wt_diff else 0,
                    "diff_stat": wt_diff.diff_stat if wt_diff else "",
                    "diff_preview": diff_txt[:4000],
                    "untracked_files": wt_diff.untracked_files if wt_diff else [],
                    "verify": verify_out,
                },
            )

        audit_prompt = (
            "You are an independent cross-family adversarial Verifier auditing a builder's work.\n"
            f"ORIGINAL TASK:\n{task.strip()}\n\n"
            f"BUILDER OUTPUT (Round {round_num}):\n{(bw.get('last_response') or '')[:4000]}\n\n"
        )
        if verify_out:
            audit_prompt += (
                f"DETERMINISTIC CHECK ({verify_cmd}): passed={verify_out['passed']} "
                f"exit={verify_out['exit_code']} elapsed_s={verify_out['elapsed_s']}\n"
                f"stdout:\n{verify_out['stdout_tail']}\nstderr:\n{verify_out['stderr_tail']}\n\n"
            )
        if diff_txt:
            audit_prompt += f"GIT DIFF:\n{diff_txt}\n\n"
        audit_prompt += (
            "Audit for logic bugs, missing edge cases, broken invariants, or incomplete requirements.\n"
            "Start with an exact line: `VERDICT: PASS` or `VERDICT: FAIL`.\n"
            "List every defect tagged with `[BLOCKER]`, `[MAJOR]`, or `[MINOR]`."
        )

        vw_warn = check_prompt_budget(v_model, audit_prompt, catalog=catalog, config=r.config)
        if vw_warn:
            warnings.append(vw_warn)

        v_spawn = r.spawn_worker(
            prompt=audit_prompt,
            name=f"bv-verifier-r{round_num}-{re.sub(r'[^a-zA-Z0-9_-]+', '-', v_model)[:20].strip('-')}",
            role="verifier",
            model=v_model,
            profile=v_prof,
            cwd=build_cwd,
            visible=visible,
            max_turns=max_turns,
            swarm_id=swarm_id,
            title=f"Build-Verify Audit R{round_num} ({v_model})",
            ephemeral=False,
            wait=True,
            timeout_seconds=timeout_seconds,
        )
        vw = v_spawn["worker"]
        tracked_wids.append(vw["worker_id"])
        audit_text = (vw.get("last_response") or "").strip()

        parsed_audit = _parse_verifier_findings(audit_text)
        verdict = parsed_audit["verdict"]
        if verify_out and not verify_out["passed"]:
            verdict = "FAIL"

        last_findings = parsed_audit["findings"]
        last_counts = parsed_audit["counts"]
        final_verdict = verdict

        r.live_store.record_timing(
            swarm_id, f"audit_round_{round_num}_ms", int((time.monotonic() - t_rnd) * 1000)
        )
        _post_board(
            r,
            swarm_id,
            sender=vw["name"],
            to="coordinator",
            kind="audit",
            text=(
                f"Round {round_num} VERDICT: {verdict} "
                f"(BLOCKER={last_counts['BLOCKER']}, MAJOR={last_counts['MAJOR']}, MINOR={last_counts['MINOR']})"
            ),
            worker_id=vw["worker_id"],
            session_id=vw.get("session_id"),
        )

        rounds.append(
            {
                "round": round_num,
                "verify_cmd": verify_out,
                "diff_stats": {
                    "files_changed": wt_diff.files_changed if wt_diff else 0,
                    "insertions": wt_diff.insertions if wt_diff else 0,
                    "deletions": wt_diff.deletions if wt_diff else 0,
                },
                "verifier": {
                    "worker_id": vw["worker_id"],
                    "model": v_model,
                    "family": v_family,
                    "family_label": v_family_label,
                    "profile": v_prof,
                    "status": vw.get("status"),
                    "verdict": verdict,
                    "findings": last_findings,
                    "counts": last_counts,
                    "audit": audit_text,
                    "error": vw.get("last_error"),
                },
            }
        )

        if final_verdict == "PASS" or round_num >= total_allowed_rounds:
            break

        # Stage 3: Automated --resume fix round on the same builder session
        fix_rounds_executed += 1
        fix_prompt = (
            f"The independent cross-family verifier ({v_model} / {v_family_label}) returned VERDICT: FAIL.\n"
            "Fix all BLOCKER and MAJOR issues below and confirm your fix:\n\n"
            f"{audit_text}"
        )
        if verify_out and not verify_out["passed"]:
            fix_prompt += (
                f"\n\nDeterministic check `{verify_cmd}` failed (exit {verify_out['exit_code']}):\n"
                f"{verify_out['stdout_tail']}\n{verify_out['stderr_tail']}"
            )
        _post_board(
            r,
            swarm_id,
            sender="coordinator",
            to=f"@{bw['name']}",
            kind="handoff",
            text=f"Fix round {fix_rounds_executed}: resuming builder with {len(last_findings)} findings.",
            worker_id=builder_wid,
        )
        t_fix = time.monotonic()
        f_res = r.send_task(
            target=builder_wid,
            prompt=fix_prompt,
            wait=True,
            timeout_seconds=timeout_seconds,
        )
        r.live_store.record_timing(
            swarm_id, f"fix_round_{fix_rounds_executed}_ms", int((time.monotonic() - t_fix) * 1000)
        )
        bw = f_res["worker"]

    elapsed_s = round(max(0.0, time.monotonic() - t0), 3)
    builder_summary = {
        "worker_id": builder_wid,
        "name": bw.get("name"),
        "model": bw.get("requested_model") or b_model,
        "resolved_model": bw.get("resolved_model") or b_model,
        "family": b_family,
        "family_label": b_family_label,
        "profile": bw.get("profile") or b_prof,
        "status": bw.get("status"),
        "turn_count": bw.get("turn_count"),
        "cwd": build_cwd,
        "worktree_path": bw.get("worktree_path"),
        "worktree_branch": bw.get("worktree_branch"),
        "last_response": bw.get("last_response") or "",
        "error": bw.get("last_error"),
    }

    verdict_record = {
        "kind": "build_verify",
        "status": final_verdict,
        "winner_label": None,
        "winner_model": b_model if final_verdict == "PASS" else None,
        "winner_family": b_family if final_verdict == "PASS" else None,
        "judge_model": v_model,
        "judge_family": v_family,
        "cross_family": cross_family_ok,
        "ranking": [],
        "model_map": {
            "builder": {"model": b_model, "family": b_family, "family_label": b_family_label},
            "verifier": {"model": v_model, "family": v_family, "family_label": v_family_label},
        },
        "summary": (
            f"VERDICT: {final_verdict} after {len(rounds)} audit round(s) "
            f"({fix_rounds_executed} fix round(s)); cross_family={cross_family_ok}."
        ),
        "findings": last_findings,
        "finding_counts": last_counts,
        "merge_command": f"hermes-flock merge {builder_wid}" if bw.get("worktree_branch") else None,
    }
    r.live_store.record_verdict(swarm_id, verdict_record)
    r.live_store.record_timing(swarm_id, "total_ms", int(elapsed_s * 1000))

    bv_summary = {
        "verdict": final_verdict,
        "cross_family": cross_family_ok,
        "fix_rounds_executed": fix_rounds_executed,
        "builder": builder_summary,
        "verifier_model": v_model,
        "verifier_family": v_family,
        "findings": last_findings,
        "finding_counts": last_counts,
        "rounds": rounds,
    }
    r.registry.update_swarm(
        swarm_id,
        worker_ids=tracked_wids,
        status="completed",
        summary=bv_summary,
    )
    r.live_store.update_run(
        swarm_id,
        status="completed",
        finished_at=time.time(),
        elapsed_s=elapsed_s,
        summary=bv_summary,
    )

    cleanup_res = None
    if ephemeral and tracked_wids:
        cleanup_res = r.delete_workers_with_retry(tracked_wids, cleanup_worktree=False)

    return {
        "mode": "build_verify",
        "swarm_id": swarm_id,
        "run_id": swarm_id,
        "backend": r.backend,
        "verdict": final_verdict,
        "cross_family": cross_family_ok,
        "fix_rounds_executed": fix_rounds_executed,
        "findings": last_findings,
        "finding_counts": last_counts,
        "scout": scout_res,
        "builder": builder_summary,
        "verifier_model": v_model,
        "verifier_family": v_family,
        "verifier_family_label": v_family_label,
        "rounds": rounds,
        "warnings": warnings,
        "board": r.registry.read_board(swarm_id),
        "elapsed_s": elapsed_s,
        "ephemeral": ephemeral,
        "cleanup": cleanup_res,
    }


# ── Topology 4: Peer-to-Peer @mention Autonomous Flock Loop ──────────────────


def run_flock_loop(
    title: str,
    goal: str,
    workers: list[dict[str, Any]],
    *,
    runner: FlockRunner | None = None,
    backend: str | None = None,
    default_cwd: str | None = None,
    max_rounds: int = 6,
    max_wall_seconds: float | None = None,
    visible: bool = False,
    ephemeral: bool = False,
    timeout_seconds: float = 300.0,
) -> dict[str, Any]:
    """Run an autonomous peer-to-peer ``@mention`` swarm loop with standby specialists and ``--resume``."""
    if not goal or not str(goal).strip():
        raise ValueError("Flock loop goal must be non-empty.")
    if not workers or not isinstance(workers, list):
        raise ValueError("Flock loop requires a non-empty list of worker specs.")

    t0 = time.monotonic()
    r = _ensure_runner(runner, backend=backend)
    catalog = _effective_catalog(r)

    roster: dict[str, dict[str, Any]] = {}
    for idx, spec in enumerate(workers, 1):
        if not isinstance(spec, dict):
            raise ValueError(f"Worker spec #{idx} must be an object.")
        w_name = str(spec.get("name") or f"worker-{idx}").strip().lower()
        if not w_name or w_name in ("all", "coordinator") or w_name in roster:
            raise ValueError(f"Invalid or duplicate worker name in flock_loop: {w_name!r}")

        raw_spec = spec.get("model") or spec.get("role")
        r_model, r_prof, r_role = resolve_model_or_role(
            raw_spec,
            profile=spec.get("profile") or "auto",
            catalog=catalog,
            config=r.config,
            mock=r.is_mock,
        )
        fam = _resolve_family(r_model, catalog, r.config)
        brief_txt = str(spec.get("brief") or "").strip()
        is_standby = bool(spec.get("standby", False)) or not bool(brief_txt)

        roster[w_name] = {
            "name": w_name,
            "role": spec.get("role") or r_role,
            "resolved_role": r_role,
            "model": r_model,
            "family": fam,
            "family_label": get_family_label(fam),
            "profile": r_prof,
            "brief": brief_txt,
            "standby": is_standby,
            "cwd": spec.get("cwd") or default_cwd,
            "worktree": bool(spec.get("worktree", False)),
            "symlink_deps": spec.get("symlink_deps"),
            "copy_files": spec.get("copy_files"),
            "toolsets": spec.get("toolsets"),
            "max_turns": spec.get("max_turns"),
            "worker_id": None,
        }

    valid_names = set(roster.keys())
    swarm_id = f"swarm-{uuid.uuid4().hex[:8]}"
    now = time.time()
    clean_title = (title or "Autonomous Flock").strip()
    roster_meta = [
        {
            k: w[k]
            for k in ("name", "role", "model", "family", "family_label", "profile", "standby", "worktree")
        }
        for w in roster.values()
    ]
    roster_desc = ", ".join(
        f"@{w['name']} ({w['model'] or 'default'}"
        + (" [standby]" if w["standby"] else "")
        + ")"
        for w in roster.values()
    )

    r.registry.create_swarm(
        {
            "swarm_id": swarm_id,
            "title": clean_title,
            "mode": "flock_loop",
            "goal": goal.strip(),
            "backend": r.backend,
            "status": "running",
            "created_at": now,
            "worker_ids": [],
            "roster": roster_meta,
        }
    )
    r.live_store.upsert_run(
        swarm_id,
        {
            "swarm_id": swarm_id,
            "mode": "flock_loop",
            "title": clean_title,
            "goal": goal.strip(),
            "backend": r.backend,
            "status": "running",
            "created_at": now,
            "roster": roster_meta,
        },
    )
    init_entry = _post_board(
        r,
        swarm_id,
        sender="coordinator",
        to="all",
        kind="swarm_init",
        text=f"Goal: {goal.strip()}\nRoster: {roster_desc}",
    )
    init_seq = init_entry["seq"] if init_entry else 1

    queued: dict[str, list[dict[str, Any]]] = {
        name: [{"sender": "coordinator", "seq": init_seq, "text": w["brief"]}]
        for name, w in roster.items()
        if not w["standby"] and w["brief"]
    }
    if not queued:
        raise ValueError(
            "At least one non-standby worker in flock_loop must have a non-empty initial brief."
        )

    protocol_block = (
        "<swarm_board_protocol>\n"
        f"Swarm Goal: {goal.strip()}\n"
        f"Roster: {roster_desc}\n"
        "Handoff Rules:\n"
        "- To hand off work or wake a standby peer, include `@<peer_name>` (exact roster name) "
        "followed by concise, actionable instructions.\n"
        "- Include `@coordinator [done]` with your final summary ONLY when your piece needs no further peer action.\n"
        "</swarm_board_protocol>"
    )

    rounds_executed = 0
    stop_reason = "completed"
    failed_workers: list[dict[str, Any]] = []
    any_succeeded = False
    max_r = max(1, int(max_rounds))

    for round_idx in range(1, max_r + 1):
        if not queued:
            stop_reason = "completed"
            break
        if max_wall_seconds is not None and (time.monotonic() - t0) >= float(max_wall_seconds):
            stop_reason = "wall_clock_budget"
            _post_board(
                r,
                swarm_id,
                sender="coordinator",
                to="all",
                kind="budget",
                text=f"Stopped before round {round_idx}: wall-clock budget ({max_wall_seconds}s) reached.",
            )
            break

        rounds_executed = round_idx
        t_rnd = time.monotonic()
        round_wids: list[str] = []
        round_names: list[str] = []

        rem_timeout = float(timeout_seconds)
        if max_wall_seconds is not None:
            remaining_wall = max(1.0, float(max_wall_seconds) - (time.monotonic() - t0))
            rem_timeout = min(rem_timeout, remaining_wall)

        for w_name, msgs in queued.items():
            spec = roster[w_name]
            inbox = "\n\n".join(
                f"[Board #{m.get('seq', '?')} from @{m['sender']}]:\n{m['text']}"
                for m in msgs
            )
            if spec["worker_id"] is None:
                full_prompt = (
                    f"{protocol_block}\n\n"
                    f"You are @{w_name}.\n"
                    + (f"Standing brief: {spec['brief']}\n\n" if spec["brief"] and round_idx > 1 else "")
                    + f"INCOMING MESSAGES:\n{inbox}"
                )
                sp = r.spawn_worker(
                    prompt=full_prompt,
                    name=w_name,
                    role=spec["resolved_role"],
                    model=spec["model"],
                    profile=spec["profile"],
                    cwd=spec["cwd"],
                    worktree=spec["worktree"],
                    symlink_deps=spec["symlink_deps"],
                    copy_files=spec["copy_files"],
                    visible=visible,
                    toolsets=spec["toolsets"],
                    max_turns=spec["max_turns"],
                    swarm_id=swarm_id,
                    title=f"{clean_title}: @{w_name}",
                    ephemeral=False,
                    post_board_done=False,
                    wait=False,
                    timeout_seconds=rem_timeout,
                )
                spec["worker_id"] = sp["worker"]["worker_id"]
            else:
                follow_prompt = (
                    f"New swarm board updates addressed to @{w_name}:\n\n{inbox}\n\n"
                    "Respond with `@<peer_name> ...` to hand off, or `@coordinator [done] <summary>` if complete."
                )
                r.send_task(
                    spec["worker_id"],
                    follow_prompt,
                    post_board_done=False,
                    wait=False,
                    timeout_seconds=rem_timeout,
                )
            round_wids.append(spec["worker_id"])
            round_names.append(w_name)

        r.registry.update_swarm(
            swarm_id,
            worker_ids=[w["worker_id"] for w in roster.values() if w.get("worker_id")],
        )

        wait_res = r.wait_workers(
            worker_ids=round_wids,
            mode="all",
            timeout_seconds=rem_timeout + 8.0,
        )
        done_by_wid = {
            w["worker_id"]: w
            for w in [*(wait_res.get("completed") or []), *(wait_res.get("still_running") or [])]
        }

        next_queued: dict[str, list[dict[str, Any]]] = {}
        round_failures = 0

        for w_name in round_names:
            wid = roster[w_name]["worker_id"]
            w = done_by_wid.get(wid) or {}
            w_status = w.get("status") or "unknown"
            reply = (w.get("last_response") or "").strip()
            err = (w.get("last_error") or "").strip()

            if w_status in ("failed", "cancelled") or not reply:
                round_failures += 1
                failed_workers.append(
                    {
                        "worker_id": wid,
                        "name": w_name,
                        "round": round_idx,
                        "status": w_status,
                        "error": err or "Worker produced no output.",
                    }
                )
                _post_board(
                    r,
                    swarm_id,
                    sender=w_name,
                    to="coordinator",
                    kind=w_status if w_status in ("failed", "cancelled") else "failed",
                    text=(err or reply or "(no output)")[:1200],
                    worker_id=wid,
                    session_id=w.get("session_id"),
                )
                continue

            any_succeeded = True
            targets, _ = _extract_peer_mentions(reply, w_name, valid_names)
            if targets:
                entry = _post_board(
                    r,
                    swarm_id,
                    sender=w_name,
                    to=", ".join(f"@{t}" for t in targets),
                    kind="handoff",
                    text=reply[:1200],
                    worker_id=wid,
                    session_id=w.get("session_id"),
                )
                seq_num = entry["seq"] if entry else "?"
                for t in targets:
                    next_queued.setdefault(t, []).append(
                        {"sender": w_name, "seq": seq_num, "text": reply}
                    )
            else:
                _post_board(
                    r,
                    swarm_id,
                    sender=w_name,
                    to="coordinator",
                    kind="done",
                    text=reply[:1200],
                    worker_id=wid,
                    session_id=w.get("session_id"),
                )

        r.live_store.record_timing(
            swarm_id, f"round_{round_idx}_ms", int((time.monotonic() - t_rnd) * 1000)
        )
        queued = next_queued

        if not queued and round_failures == len(round_names) and not any_succeeded:
            stop_reason = "error"
            break
        if queued and round_idx == max_r:
            stop_reason = "max_rounds"

    tracked_wids = [w["worker_id"] for w in roster.values() if w.get("worker_id")]
    final_workers = [r.get_status(worker_id=wid)["worker"] for wid in tracked_wids]
    standby_unused = [name for name, spec in roster.items() if spec["standby"] and spec["worker_id"] is None]
    standby_activated = [name for name, spec in roster.items() if spec["standby"] and spec["worker_id"] is not None]
    elapsed_s = round(max(0.0, time.monotonic() - t0), 3)
    final_status = "failed" if stop_reason == "error" else "completed"

    loop_summary = {
        "goal": goal.strip(),
        "stop_reason": stop_reason,
        "rounds_executed": rounds_executed,
        "worker_count": len(final_workers),
        "standby_activated": standby_activated,
        "standby_unused": standby_unused,
        "failed_workers": failed_workers,
        "roster": roster_meta,
    }
    r.live_store.record_verdict(
        swarm_id,
        {
            "kind": "flock_loop",
            "status": "FAILED" if final_status == "failed" else "COMPLETED",
            "winner_label": None,
            "winner_model": None,
            "winner_family": None,
            "judge_model": None,
            "judge_family": None,
            "ranking": [],
            "model_map": {
                w["name"]: {
                    "model": w["model"],
                    "family": w["family"],
                    "family_label": w["family_label"],
                    "standby": w["standby"],
                }
                for w in roster.values()
            },
            "summary": (
                f"Flock loop ended ({stop_reason}) after {rounds_executed} round(s), "
                f"{len(final_workers)} active worker(s), {len(standby_activated)} standby woken."
            ),
            "findings": [],
            "merge_command": None,
        },
    )
    r.live_store.record_timing(swarm_id, "total_ms", int(elapsed_s * 1000))
    r.registry.update_swarm(
        swarm_id,
        worker_ids=tracked_wids,
        status=final_status,
        summary=loop_summary,
    )
    r.live_store.update_run(
        swarm_id,
        status=final_status,
        finished_at=time.time(),
        elapsed_s=elapsed_s,
        summary=loop_summary,
    )

    cleanup_res = None
    if ephemeral and tracked_wids:
        cleanup_res = r.delete_workers_with_retry(tracked_wids, cleanup_worktree=False)

    return {
        "mode": "flock_loop",
        "swarm_id": swarm_id,
        "run_id": swarm_id,
        "backend": r.backend,
        "title": clean_title,
        "goal": goal.strip(),
        "stop_reason": stop_reason,
        "rounds_executed": rounds_executed,
        "workers": final_workers,
        "standby_activated": standby_activated,
        "standby_unused": standby_unused,
        "failed_workers": failed_workers,
        "roster": roster_meta,
        "board": r.registry.read_board(swarm_id),
        "elapsed_s": elapsed_s,
        "ephemeral": ephemeral,
        "cleanup": cleanup_res,
    }


# ── Topology 5: Parallel Fan-Out Flock (+ Optional Cross-Family Synthesis) ───


def run_flock(
    title: str,
    tasks: list[dict[str, Any]],
    *,
    runner: FlockRunner | None = None,
    backend: str | None = None,
    default_model: str | None = None,
    default_provider: str | None = None,
    default_profile: str | None = "auto",
    default_reasoning: str | None = None,
    default_cwd: str | None = None,
    symlink_deps: list[str] | None = None,
    copy_files: list[str] | None = None,
    synthesize: bool = False,
    synthesizer: str | None = None,
    synthesis_prompt: str | None = None,
    visible: bool = False,
    yolo: bool = True,
    ephemeral: bool = False,
    wait: bool = True,
    timeout_seconds: float = 600.0,
) -> dict[str, Any]:
    """Fan out independent task slices in parallel with an optional cross-family synthesis step."""
    if not tasks or not isinstance(tasks, list):
        raise ValueError("Flock fan-out requires a non-empty list of task objects.")

    t0 = time.monotonic()
    r = _ensure_runner(runner, backend=backend)
    catalog = _effective_catalog(r)

    resolved_tasks: list[dict[str, Any]] = []
    for raw_t in tasks:
        if not isinstance(raw_t, dict):
            resolved_tasks.append(raw_t)
            continue
        t_copy = dict(raw_t)
        if not t_copy.get("model") and t_copy.get("role"):
            rm, rp, rname = resolve_model_or_role(
                str(t_copy["role"]),
                profile=t_copy.get("profile") or default_profile or "auto",
                catalog=catalog,
                config=r.config,
                mock=r.is_mock,
            )
            if rm:
                t_copy["model"] = rm
            if rp and not t_copy.get("profile"):
                t_copy["profile"] = rp
            if rname:
                t_copy["role"] = rname
        resolved_tasks.append(t_copy)

    do_synthesis = bool(synthesize or synthesizer or synthesis_prompt)
    clean_title = (title or "Parallel Flock").strip()

    t_fan = time.monotonic()
    sw = r.dispatch_swarm(
        title=clean_title,
        tasks=resolved_tasks,
        mode="flock",
        goal=f"Parallel fan-out ({len(tasks)} tasks)",
        default_model=default_model,
        default_provider=default_provider,
        default_profile=default_profile,
        default_reasoning=default_reasoning,
        default_cwd=default_cwd,
        symlink_deps=symlink_deps,
        copy_files=copy_files,
        visible=visible,
        yolo=yolo,
        ephemeral=False,
        detached=not wait,
        wait=wait,
        timeout_seconds=timeout_seconds,
    )
    swarm_id = sw["swarm_id"]

    if not wait:
        return {
            "mode": "flock",
            "swarm_id": swarm_id,
            "run_id": swarm_id,
            "backend": r.backend,
            "title": clean_title,
            "worker_count": sw.get("worker_count", len(tasks)),
            "workers": sw.get("workers") or [],
            "synthesis": None,
            "board": sw.get("board") or r.registry.read_board(swarm_id),
            "ephemeral": ephemeral,
            "cleanup": None,
        }

    fanout_ms = int((time.monotonic() - t_fan) * 1000)
    r.live_store.record_timing(swarm_id, "fanout_ms", fanout_ms)

    completed = list(sw.get("completed") or [])
    still_running = list(sw.get("still_running") or [])
    all_workers = [*completed, *still_running]
    tracked_wids = [w["worker_id"] for w in all_workers if w.get("worker_id")]
    roster_meta = [
        {
            "name": w.get("name"),
            "role": w.get("role") or "worker",
            "model": w.get("requested_model"),
            "family": w.get("family"),
            "family_label": w.get("family_label") or get_family_label(w.get("family")),
            "profile": w.get("profile"),
            "worktree": bool(w.get("worktree", False)),
        }
        for w in all_workers
    ]
    r.live_store.update_run(swarm_id, roster=roster_meta)

    synthesis_res: dict[str, Any] | None = None
    if do_synthesis and completed:
        r.live_store.update_run(swarm_id, status="running", finished_at=None)
        worker_models = [
            str(w.get("requested_model") or w.get("resolved_model") or "")
            for w in completed
            if w.get("requested_model") or w.get("resolved_model")
        ]
        if synthesizer:
            s_model, s_prof, _ = resolve_model_or_role(
                synthesizer,
                catalog=catalog,
                config=r.config,
                mock=r.is_mock,
            )
            assert s_model is not None
        else:
            s_model, s_prof = pick_cross_family_verifier(
                worker_models,
                catalog=catalog,
                config=r.config,
                mock=r.is_mock,
            )
        s_family = _resolve_family(s_model, catalog, r.config)
        s_family_label = get_family_label(s_family)

        slice_blocks = [
            f"### {w.get('name')} ({w.get('requested_model')} / {w.get('status')})\n"
            f"{(w.get('last_response') or w.get('last_error') or '(no output)')[:3000]}"
            for w in completed
        ]
        synth_instruction = (
            synthesis_prompt.strip()
            if synthesis_prompt and synthesis_prompt.strip()
            else "Synthesize all parallel worker outputs below into a single cohesive, actionable report, highlighting consensus, gaps, and next steps."
        )
        full_synth_prompt = (
            f"{synth_instruction}\n\n"
            f"FLOCK TITLE: {clean_title}\n\n"
            "WORKER OUTPUTS:\n"
            + "\n\n---\n\n".join(slice_blocks)
        )

        t_syn = time.monotonic()
        s_spawn = r.spawn_worker(
            prompt=full_synth_prompt,
            name=f"flock-synth-{re.sub(r'[^a-zA-Z0-9_-]+', '-', s_model)[:20].strip('-')}",
            role="planner",
            model=s_model,
            profile=s_prof,
            cwd=default_cwd,
            visible=visible,
            swarm_id=swarm_id,
            title=f"{clean_title}: Synthesis ({s_model})",
            ephemeral=False,
            wait=True,
            timeout_seconds=timeout_seconds,
        )
        r.live_store.record_timing(swarm_id, "synthesis_ms", int((time.monotonic() - t_syn) * 1000))
        sw_syn = s_spawn["worker"]
        tracked_wids.append(sw_syn["worker_id"])
        synthesis_res = {
            "worker_id": sw_syn["worker_id"],
            "model": sw_syn.get("requested_model") or s_model,
            "resolved_model": sw_syn.get("resolved_model") or s_model,
            "family": s_family,
            "family_label": s_family_label,
            "profile": sw_syn.get("profile") or s_prof,
            "status": sw_syn.get("status"),
            "summary": sw_syn.get("last_response") or "",
            "error": sw_syn.get("last_error"),
        }
        r.live_store.record_verdict(
            swarm_id,
            {
                "kind": "flock",
                "status": "COMPLETED",
                "winner_label": None,
                "winner_model": None,
                "winner_family": None,
                "judge_model": s_model,
                "judge_family": s_family,
                "ranking": [],
                "model_map": {},
                "summary": (synthesis_res["summary"] or "")[:800],
                "findings": [],
                "merge_command": None,
            },
        )

    elapsed_s = round(max(0.0, time.monotonic() - t0), 3)
    final_status = "running" if still_running else "completed"
    flock_summary = {
        "title": clean_title,
        "completed_count": len(completed),
        "still_running_count": len(still_running),
        "timed_out": bool(sw.get("timed_out", False)),
        "synthesis": synthesis_res,
    }
    r.live_store.record_timing(swarm_id, "total_ms", int(elapsed_s * 1000))
    r.registry.update_swarm(
        swarm_id,
        worker_ids=tracked_wids,
        status=final_status,
        summary=flock_summary,
    )
    r.live_store.update_run(
        swarm_id,
        status=final_status,
        finished_at=time.time() if final_status == "completed" else None,
        elapsed_s=elapsed_s,
        summary=flock_summary,
    )

    cleanup_res = None
    if ephemeral and tracked_wids and not still_running:
        cleanup_res = r.delete_workers_with_retry(tracked_wids, cleanup_worktree=False)

    return {
        "mode": "flock",
        "swarm_id": swarm_id,
        "run_id": swarm_id,
        "backend": r.backend,
        "title": clean_title,
        "completed": completed,
        "still_running": still_running,
        "timed_out": bool(sw.get("timed_out", False)),
        "workers": all_workers,
        "synthesis": synthesis_res,
        "board": r.registry.read_board(swarm_id),
        "elapsed_s": elapsed_s,
        "ephemeral": ephemeral,
        "cleanup": cleanup_res,
    }


# Convenience aliases
run_race = run_code_race
run_swarm_loop = run_flock_loop

__all__ = [
    "VALID_PRESETS",
    "merge_race_winner",
    "run_build_verify",
    "run_code_race",
    "run_council",
    "run_flock",
    "run_flock_loop",
    "run_race",
    "run_swarm_loop",
    "run_verify_cmd",
]
