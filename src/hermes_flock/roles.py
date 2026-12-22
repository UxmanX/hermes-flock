"""Dynamic, provider-agnostic model-family inference, cognitive roles, and guardrails."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

from .config import FlockConfig

MODEL_FAMILIES: tuple[str, ...] = (
    "anthropic",
    "openai",
    "google",
    "deepseek",
    "xai",
    "meta",
    "mistral",
    "qwen",
    "local",
    "other",
)

FAMILY_LABELS: dict[str, str] = {
    "anthropic": "Anthropic",
    "openai": "OpenAI",
    "google": "Google",
    "deepseek": "DeepSeek",
    "xai": "xAI",
    "meta": "Meta",
    "mistral": "Mistral",
    "qwen": "Qwen",
    "local": "Local",
    "other": "Other",
}

CORE_ROLES: tuple[str, ...] = (
    "architect",
    "builder",
    "planner",
    "reasoner",
    "verifier",
    "redteam",
    "scout",
    "fast",
    "utility",
)

ROLE_PURPOSES: dict[str, str] = {
    "architect": "System design, complex refactors, subtle trade-offs, and high-stakes reviews.",
    "builder": "Primary code implementation, multi-step tool execution, and test authoring.",
    "planner": "Task decomposition, algorithm design, and multi-proposal synthesis.",
    "reasoner": "Deep formal reasoning, debugging hard invariants, and mathematical analysis.",
    "verifier": "Independent cross-family verification, adversarial code audit, and bug hunting.",
    "redteam": "Adversarial red-teaming, security/edge-case probing, and fault analysis.",
    "scout": "Fast repository reconnaissance, symbol discovery, and file triage.",
    "fast": "Low-latency well-scoped edits, summaries, and balanced helper tasks.",
    "utility": "Cost-efficient formatting, extraction, boilerplate, and smoke checks.",
}

VALID_REASONING_EFFORTS: tuple[str, ...] = (
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)

_OPENAI_O_SERIES_RE = re.compile(r"(?:^|[-_/:.])o[134](?:$|[-_/:.])")
_LOCAL_PREFIX_RE = re.compile(r"^(?:ollama|lmstudio|vllm|llamacpp|llama\.cpp|local)[/:]")
_LOCAL_PROVIDERS = frozenset({"ollama", "lmstudio", "vllm", "llamacpp", "llama.cpp", "local"})

_TEXT_ONLY_PATTERNS = (
    "deepseek-r1",
    "deepseek-v3",
    "deepseek-chat",
    "deepseek-reasoner",
    "codestral",
    "codex-mini",
    "o1-mini",
    "o3-mini",
)

_KNOWN_REASONING_CONSTRAINTS: dict[str, tuple[str, ...]] = {
    "deepseek-r1": ("none", "high", "max"),
    "deepseek-reasoner": ("none", "high", "max"),
    "o3": ("low", "medium", "high"),
    "o3-pro": ("low", "medium", "high"),
    "o3-mini": ("low", "medium", "high"),
    "o4-mini": ("low", "medium", "high"),
}

# Clean generic multi-family mock/fallback pool (zero corporate/private identifiers)
_MOCK_POOL: tuple[dict[str, Any], ...] = (
    {
        "model_id": "claude-opus-4",
        "alias": "claude-opus-4",
        "profile": "default",
        "provider": "anthropic",
        "family": "anthropic",
        "context_length": 200_000,
        "supports_vision": True,
    },
    {
        "model_id": "gpt-5",
        "alias": "gpt-5",
        "profile": "default",
        "provider": "openai",
        "family": "openai",
        "context_length": 400_000,
        "supports_vision": True,
    },
    {
        "model_id": "deepseek-r1",
        "alias": "deepseek-r1",
        "profile": "default",
        "provider": "deepseek",
        "family": "deepseek",
        "context_length": 128_000,
        "supports_vision": False,
    },
    {
        "model_id": "gemini-2.5-pro",
        "alias": "gemini-2.5-pro",
        "profile": "default",
        "provider": "google",
        "family": "google",
        "context_length": 1_000_000,
        "supports_vision": True,
    },
    {
        "model_id": "grok-3",
        "alias": "grok-3",
        "profile": "default",
        "provider": "xai",
        "family": "xai",
        "context_length": 131_072,
        "supports_vision": True,
    },
    {
        "model_id": "gpt-5-mini",
        "alias": "gpt-5-mini",
        "profile": "default",
        "provider": "openai",
        "family": "openai",
        "context_length": 200_000,
        "supports_vision": True,
    },
    {
        "model_id": "claude-haiku-4",
        "alias": "claude-haiku-4",
        "profile": "default",
        "provider": "anthropic",
        "family": "anthropic",
        "context_length": 200_000,
        "supports_vision": True,
    },
)


@dataclass
class RoleSpec:
    """Resolved cognitive role mapping to a concrete model, profile, and family."""

    role: str
    model: str
    profile: str = "auto"
    provider: str = ""
    family: str = "other"
    context_length: int | None = None
    supports_vision: bool = True
    supported_reasoning: tuple[str, ...] | None = None
    max_recommended_prompt_chars: int | None = None
    fallback_model: str | None = None
    purpose: str = ""
    source: str = "default"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.supported_reasoning is not None:
            data["supported_reasoning"] = list(self.supported_reasoning)
        data["family_label"] = get_family_label(self.family)
        return data


def get_family_label(family: str | None) -> str:
    """Return human-readable display label for a canonical model family."""
    return FAMILY_LABELS.get(str(family or "other").strip().lower(), "Other")


def infer_model_family(
    model: str | None,
    *,
    provider: str | None = None,
    base_url: str | None = None,
) -> str:
    """Infer the canonical model family from model ID, alias, provider, or base URL.

    Returns one of: ``anthropic``, ``openai``, ``google``, ``deepseek``, ``xai``,
    ``meta``, ``mistral``, ``qwen``, ``local``, ``other``.
    """
    m = (model or "").strip().lower()
    p = (provider or "").strip().lower()
    u = (base_url or "").strip().lower()

    # Explicit local runtime indicators take precedence for local/Ollama setups
    if _LOCAL_PREFIX_RE.match(m) or p in _LOCAL_PROVIDERS:
        return "local"
    if any(host in u for host in ("localhost", "127.0.0.1", "0.0.0.0", ":11434")):
        return "local"

    # Model-name inference across major families
    if any(tok in m for tok in ("claude", "opus", "sonnet", "haiku", "anthropic")):
        return "anthropic"
    if "deepseek" in m or "r1-distill" in m:
        return "deepseek"
    if any(tok in m for tok in ("gemini", "gemma", "palm")):
        return "google"
    if "grok" in m:
        return "xai"
    if any(tok in m for tok in ("mistral", "mixtral", "codestral", "devstral", "pixtral", "ministral", "magistral")):
        return "mistral"
    if any(tok in m for tok in ("qwen", "qwq", "qvq")):
        return "qwen"
    if any(tok in m for tok in ("llama", "codellama")):
        return "meta"
    if (
        any(tok in m for tok in ("gpt-", "gpt4", "gpt5", "chatgpt", "codex", "openai"))
        or bool(_OPENAI_O_SERIES_RE.search(m))
        or m in ("o1", "o3", "o4", "o3pro", "o1pro")
    ):
        return "openai"

    # Provider / URL fallback when model name is an opaque alias
    combined_hint = f"{p} {u}"
    if "anthropic" in combined_hint:
        return "anthropic"
    if "openai" in combined_hint:
        return "openai"
    if any(tok in combined_hint for tok in ("google", "gemini", "vertex", "googleapis")):
        return "google"
    if "deepseek" in combined_hint:
        return "deepseek"
    if any(tok in combined_hint for tok in ("xai", "x.ai", "x-ai")):
        return "xai"
    if "mistral" in combined_hint:
        return "mistral"
    if "qwen" in combined_hint or "dashscope" in combined_hint:
        return "qwen"
    if "meta" in combined_hint:
        return "meta"
    if any(tok in combined_hint for tok in ("ollama", "lmstudio", "vllm", "local")):
        return "local"

    return "other"


# Backwards-compatible alias
get_model_family = infer_model_family


def _extract_catalog_candidates(
    catalog: dict[str, Any] | None,
    *,
    mock: bool = False,
) -> list[dict[str, Any]]:
    """Flatten discovered models from a catalog dict into scored candidate entries."""
    candidates: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    if isinstance(catalog, dict):
        raw_models: list[dict[str, Any]] = []
        if isinstance(catalog.get("all_models"), list):
            raw_models.extend(m for m in catalog["all_models"] if isinstance(m, dict))
        elif isinstance(catalog.get("models"), list):
            raw_models.extend(m for m in catalog["models"] if isinstance(m, dict))
        elif isinstance(catalog.get("profiles"), list):
            for prof in catalog["profiles"]:
                if isinstance(prof, dict) and isinstance(prof.get("models"), list):
                    raw_models.extend(m for m in prof["models"] if isinstance(m, dict))

        for entry in raw_models:
            model_id = str(entry.get("model_id") or "").strip()
            alias = str(entry.get("alias") or "").strip() or None
            token = alias or model_id
            if not token:
                continue
            profile = str(entry.get("profile") or "default").strip() or "default"
            provider = str(entry.get("provider") or "").strip()
            base_url = str(entry.get("base_url") or "").strip()
            key = (profile.lower(), token.lower())
            if key in seen:
                continue
            seen.add(key)

            # Infer family primarily from real model_id, falling back to alias/provider/base_url
            family = infer_model_family(model_id or token, provider=provider, base_url=base_url)
            if family == "other" and alias:
                family = infer_model_family(alias, provider=provider, base_url=base_url)

            vis_raw = entry.get("supports_vision")
            vis = vis_raw if isinstance(vis_raw, bool) else _infer_vision_default(model_id or token)
            candidates.append(
                {
                    "token": token,
                    "model_id": model_id or token,
                    "alias": alias,
                    "profile": profile,
                    "provider": provider,
                    "base_url": base_url,
                    "family": family,
                    "context_length": entry.get("context_length"),
                    "supports_vision": vis,
                    "is_default": bool(entry.get("is_default", False)),
                    "source": "catalog",
                }
            )

    if not candidates and mock:
        for item in _MOCK_POOL:
            candidates.append(
                {
                    "token": item["alias"],
                    "model_id": item["model_id"],
                    "alias": item["alias"],
                    "profile": item["profile"],
                    "provider": item["provider"],
                    "base_url": "",
                    "family": item["family"],
                    "context_length": item["context_length"],
                    "supports_vision": item["supports_vision"],
                    "is_default": item["alias"] == "claude-opus-4",
                    "source": "mock",
                }
            )
    elif not candidates:
        for item in _MOCK_POOL:
            candidates.append(
                {
                    "token": item["alias"],
                    "model_id": item["model_id"],
                    "alias": item["alias"],
                    "profile": "auto",
                    "provider": item["provider"],
                    "base_url": "",
                    "family": item["family"],
                    "context_length": item["context_length"],
                    "supports_vision": item["supports_vision"],
                    "is_default": item["alias"] == "claude-opus-4",
                    "source": "default",
                }
            )

    return candidates


def _infer_vision_default(model: str | None) -> bool:
    low = (model or "").strip().lower()
    if not low:
        return True
    return not any(pat in low for pat in _TEXT_ONLY_PATTERNS)


def _score_candidate_for_role(role: str, cand: dict[str, Any]) -> float:
    m = f"{cand.get('model_id', '')} {cand.get('alias') or ''}".lower()
    fam = str(cand.get("family") or "other")
    ctx = cand.get("context_length") or 0
    is_small = any(t in m for t in ("mini", "flash", "haiku", "nano", "small", "lite", "fast", "8b", "7b", "3b"))
    is_flagship = any(t in m for t in ("opus", "gpt-5", "gpt-4.1", "gpt-4o", "sonnet", "gemini-2.5-pro", "gemini-2.0-pro", "grok-3", "pro"))
    is_reasoning = any(t in m for t in ("r1", "reasoner", "o3", "o1", "o4", "thinking", "qwq"))
    is_coder = any(t in m for t in ("codex", "coder", "codestral", "devstral", "sonnet", "gpt-5", "opus"))

    score = 10.0
    if cand.get("is_default"):
        score += 1.5
    if ctx >= 200_000:
        score += 1.0

    if role == "architect":
        if is_flagship:
            score += 8.0
        if fam == "anthropic":
            score += 5.0
        elif fam in ("openai", "google"):
            score += 3.5
        if is_small:
            score -= 6.0
    elif role == "builder":
        if is_coder:
            score += 7.0
        if is_flagship:
            score += 6.0
        if fam == "openai":
            score += 4.5
        elif fam in ("anthropic", "deepseek"):
            score += 3.5
        if is_small:
            score -= 5.0
    elif role == "planner":
        if is_flagship or is_reasoning:
            score += 7.0
        if ctx >= 400_000:
            score += 4.0
        if fam in ("google", "openai", "anthropic"):
            score += 3.0
        if is_small:
            score -= 5.0
    elif role in ("reasoner", "verifier", "redteam"):
        if is_reasoning:
            score += 9.0
        if is_flagship:
            score += 5.0
        if fam in ("deepseek", "openai", "anthropic", "xai"):
            score += 3.0
        if is_small:
            score -= 4.0
    elif role in ("scout", "fast", "utility"):
        if is_small:
            score += 9.0
        if fam == "local" and role == "utility":
            score += 4.0
        if is_reasoning:
            score -= 4.0
        if role == "scout" and ctx >= 200_000:
            score += 3.0

    return score


def _find_catalog_entry(
    model: str | None,
    catalog: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if not model or not isinstance(catalog, dict):
        return None
    target = model.strip().lower()
    raw_models: list[dict[str, Any]] = []
    if isinstance(catalog.get("all_models"), list):
        raw_models = catalog["all_models"]
    elif isinstance(catalog.get("models"), list):
        raw_models = catalog["models"]
    elif isinstance(catalog.get("profiles"), list):
        for p in catalog["profiles"]:
            if isinstance(p, dict) and isinstance(p.get("models"), list):
                raw_models.extend(p["models"])

    for entry in raw_models:
        if not isinstance(entry, dict):
            continue
        if (entry.get("alias") or "").lower() == target or (entry.get("model_id") or "").lower() == target:
            return entry
    return None


def build_role_matrix(
    catalog: dict[str, Any] | None = None,
    *,
    config: FlockConfig | None = None,
    mock: bool = False,
) -> dict[str, RoleSpec]:
    """Build the 9-role cognitive matrix from discovered Hermes models + ``flock.toml`` overrides."""
    candidates = _extract_catalog_candidates(catalog, mock=mock)
    matrix: dict[str, RoleSpec] = {}

    def _pick_best(role: str, *, exclude_families: set[str] | None = None) -> dict[str, Any]:
        pool = candidates
        if exclude_families:
            diff = [c for c in candidates if c["family"] not in exclude_families]
            if diff:
                pool = diff
        ranked = sorted(
            pool,
            key=lambda c: (-_score_candidate_for_role(role, c), c["token"].lower()),
        )
        return ranked[0]

    # Resolve primary creative/build roles first
    for role in ("architect", "builder", "planner", "reasoner", "scout", "fast", "utility"):
        # Encourage builder and architect to use distinct families when multiple exist
        exclude = {matrix["architect"].family} if role == "builder" and "architect" in matrix else None
        chosen = _pick_best(role, exclude_families=exclude)
        alt = _pick_best(role, exclude_families={chosen["family"]})
        matrix[role] = RoleSpec(
            role=role,
            model=chosen["token"],
            profile=chosen["profile"],
            provider=chosen["provider"],
            family=chosen["family"],
            context_length=chosen.get("context_length"),
            supports_vision=bool(chosen.get("supports_vision", True)),
            supported_reasoning=_KNOWN_REASONING_CONSTRAINTS.get(chosen["model_id"].lower()),
            fallback_model=alt["token"] if alt["token"] != chosen["token"] else None,
            purpose=ROLE_PURPOSES[role],
            source=chosen["source"],
        )

    # Guarantee verifier and redteam choose a DIFFERENT family from builder whenever >=2 families exist
    builder_family = matrix["builder"].family
    for role in ("verifier", "redteam"):
        exclude_set = {builder_family}
        if role == "redteam" and "verifier" in matrix:
            # Try a third family if available, else still differ from builder
            third = [c for c in candidates if c["family"] not in {builder_family, matrix["verifier"].family}]
            if third:
                exclude_set.add(matrix["verifier"].family)
        chosen = _pick_best(role, exclude_families=exclude_set)
        alt = _pick_best(role, exclude_families={chosen["family"]})
        matrix[role] = RoleSpec(
            role=role,
            model=chosen["token"],
            profile=chosen["profile"],
            provider=chosen["provider"],
            family=chosen["family"],
            context_length=chosen.get("context_length"),
            supports_vision=bool(chosen.get("supports_vision", True)),
            supported_reasoning=_KNOWN_REASONING_CONSTRAINTS.get(chosen["model_id"].lower()),
            fallback_model=alt["token"] if alt["token"] != chosen["token"] else None,
            purpose=ROLE_PURPOSES[role],
            source=chosen["source"],
        )

    # Apply explicit flock.toml role overrides
    if config is not None and config.roles:
        for raw_role, override in config.roles.items():
            norm_role = raw_role.strip().lower().replace("-", "_")
            base = matrix.get(norm_role)
            model_val = (override.model or (base.model if base else "")).strip()
            if not model_val:
                continue
            cat_entry = _find_catalog_entry(model_val, catalog)
            provider_val = override.provider or (cat_entry.get("provider") if cat_entry else "") or (base.provider if base else "")
            profile_val = override.profile or (cat_entry.get("profile") if cat_entry else None) or (base.profile if base else "auto")
            family_val = (
                override.family.strip().lower()
                if override.family
                else infer_model_family(
                    str(cat_entry.get("model_id") if cat_entry else model_val),
                    provider=provider_val,
                    base_url=str(cat_entry.get("base_url") or "") if cat_entry else None,
                )
            )
            ctx_val = (
                override.context_length
                if override.context_length is not None
                else (cat_entry.get("context_length") if cat_entry else None)
                or (base.context_length if base else None)
            )
            if override.supports_vision is not None:
                vis_val = bool(override.supports_vision)
            elif cat_entry and isinstance(cat_entry.get("supports_vision"), bool):
                vis_val = bool(cat_entry["supports_vision"])
            else:
                vis_val = _infer_vision_default(model_val)

            matrix[norm_role] = RoleSpec(
                role=norm_role,
                model=model_val,
                profile=str(profile_val),
                provider=str(provider_val),
                family=family_val,
                context_length=ctx_val,
                supports_vision=vis_val,
                supported_reasoning=(override.reasoning,) if override.reasoning else _KNOWN_REASONING_CONSTRAINTS.get(model_val.lower()),
                max_recommended_prompt_chars=override.max_prompt_chars,
                fallback_model=override.fallback_model or (base.fallback_model if base else None),
                purpose=override.purpose or (base.purpose if base else ROLE_PURPOSES.get(norm_role, "")),
                source="config",
            )

    return matrix


def list_roles(
    *,
    catalog: dict[str, Any] | None = None,
    config: FlockConfig | None = None,
    mock: bool = False,
) -> list[dict[str, Any]]:
    """Return structured role definitions sorted in logical workflow order."""
    matrix = build_role_matrix(catalog, config=config, mock=mock)
    ordered_keys = [r for r in CORE_ROLES if r in matrix] + sorted(
        k for k in matrix if k not in CORE_ROLES
    )
    return [matrix[k].to_dict() for k in ordered_keys]


def resolve_role(
    role: str,
    *,
    catalog: dict[str, Any] | None = None,
    config: FlockConfig | None = None,
    mock: bool = False,
) -> RoleSpec:
    """Resolve a cognitive role name into its ``RoleSpec``."""
    matrix = build_role_matrix(catalog, config=config, mock=mock)
    key = (role or "").strip().lower().replace("-", "_")
    if key not in matrix:
        valid = ", ".join(sorted(matrix))
        raise ValueError(f"Unknown role {role!r}. Valid roles: {valid}")
    return matrix[key]


def resolve_model_or_role(
    model_or_role: str | None,
    *,
    profile: str | None = "auto",
    catalog: dict[str, Any] | None = None,
    config: FlockConfig | None = None,
    mock: bool = False,
) -> tuple[str | None, str, str | None]:
    """Accept either a cognitive role name (e.g. ``'architect'``) or a model ID/alias.

    Returns ``(model, profile, resolved_role_name_or_None)``.
    """
    if not model_or_role or not str(model_or_role).strip():
        return None, profile or "auto", None
    token = str(model_or_role).strip()
    norm = token.lower().replace("-", "_")
    matrix = build_role_matrix(catalog, config=config, mock=mock)
    if norm in matrix:
        spec = matrix[norm]
        chosen_profile = spec.profile if (not profile or profile == "auto") else profile
        return spec.model, str(chosen_profile), norm
    return token, profile or "auto", None


def pick_cross_family_verifier(
    builder_models: list[str],
    *,
    catalog: dict[str, Any] | None = None,
    config: FlockConfig | None = None,
    fast: bool = False,
    require_vision: bool = False,
    mock: bool = False,
) -> tuple[str, str]:
    """Select an adversarial verifier from a DIFFERENT model family than *builder_models*.

    Guarantees a different model family whenever >= 2 distinct families exist in the
    configured roles or discovered Hermes catalog. Returns ``(model, profile)``.
    """
    matrix = build_role_matrix(catalog, config=config, mock=mock)

    def _family_of(spec: str) -> str:
        norm = spec.strip().lower().replace("-", "_")
        if norm in matrix:
            return matrix[norm].family
        cat_entry = _find_catalog_entry(spec, catalog)
        if cat_entry:
            return infer_model_family(
                str(cat_entry.get("model_id") or spec),
                provider=str(cat_entry.get("provider") or ""),
                base_url=str(cat_entry.get("base_url") or ""),
            )
        return infer_model_family(spec)

    used_families = {_family_of(m) for m in builder_models if m and str(m).strip()}
    candidates = _extract_catalog_candidates(catalog, mock=mock)

    # Include any explicit config role overrides at top priority
    ordered_pool: list[dict[str, Any]] = []
    seen_tokens: set[str] = set()

    role_order = (
        ("fast", "verifier", "architect", "reasoner", "builder")
        if fast
        else ("verifier", "redteam", "reasoner", "architect", "planner", "builder", "fast")
    )
    for rname in role_order:
        spec = matrix.get(rname)
        if spec and spec.model.lower() not in seen_tokens:
            seen_tokens.add(spec.model.lower())
            ordered_pool.append(
                {
                    "token": spec.model,
                    "model_id": spec.model,
                    "profile": spec.profile,
                    "family": spec.family,
                    "supports_vision": spec.supports_vision,
                    "priority": 100 - role_order.index(rname),
                }
            )

    target_role = "fast" if fast else "verifier"
    for cand in sorted(
        candidates,
        key=lambda c: (-_score_candidate_for_role(target_role, c), c["token"].lower()),
    ):
        if cand["token"].lower() not in seen_tokens:
            seen_tokens.add(cand["token"].lower())
            ordered_pool.append(
                {
                    "token": cand["token"],
                    "model_id": cand["model_id"],
                    "profile": cand["profile"],
                    "family": cand["family"],
                    "supports_vision": bool(cand.get("supports_vision", True)),
                    "priority": _score_candidate_for_role(target_role, cand),
                }
            )

    # Filter tiers: (1) cross-family + vision, (2) cross-family any, (3) vision any, (4) best any
    tiers: list[list[dict[str, Any]]] = []
    if require_vision:
        tiers.append([c for c in ordered_pool if c["family"] not in used_families and c["supports_vision"]])
    tiers.append([c for c in ordered_pool if c["family"] not in used_families])
    if require_vision:
        tiers.append([c for c in ordered_pool if c["supports_vision"]])
    tiers.append(ordered_pool)

    for tier in tiers:
        if tier:
            return str(tier[0]["token"]), str(tier[0]["profile"] or "auto")

    return "claude-opus-4", "auto"


def pick_cross_family_panel(
    *,
    preset: str = "balanced",
    proposer_count: int | None = None,
    catalog: dict[str, Any] | None = None,
    config: FlockConfig | None = None,
    mock: bool = False,
) -> dict[str, Any]:
    """Select maximally diverse cross-family proposers and an independent judge for a preset."""
    preset_key = (preset or "balanced").strip().lower()
    default_counts = {"fast": 2, "balanced": 3, "max": 4}
    if preset_key not in default_counts:
        raise ValueError(f"Unknown preset {preset!r}. Expected: fast, balanced, max.")
    target_n = max(1, int(proposer_count or default_counts[preset_key]))

    candidates = _extract_catalog_candidates(catalog, mock=mock)
    role_hint = "fast" if preset_key == "fast" else "architect"
    ranked = sorted(
        candidates,
        key=lambda c: (-_score_candidate_for_role(role_hint, c), c["token"].lower()),
    )

    proposers: list[dict[str, str]] = []
    used_families: set[str] = set()
    used_tokens: set[str] = set()

    # Pass 1: maximize distinct model families
    for cand in ranked:
        if len(proposers) >= target_n:
            break
        if cand["family"] in used_families:
            continue
        proposers.append(
            {
                "model": cand["token"],
                "profile": cand["profile"],
                "family": cand["family"],
            }
        )
        used_families.add(cand["family"])
        used_tokens.add(cand["token"].lower())

    # Pass 2: fill remaining slots if user has fewer families than target_n
    for cand in ranked:
        if len(proposers) >= target_n:
            break
        if cand["token"].lower() in used_tokens:
            continue
        proposers.append(
            {
                "model": cand["token"],
                "profile": cand["profile"],
                "family": cand["family"],
            }
        )
        used_tokens.add(cand["token"].lower())

    judge_model, judge_profile = pick_cross_family_verifier(
        [p["model"] for p in proposers],
        catalog=catalog,
        config=config,
        fast=(preset_key == "fast"),
        mock=mock,
    )
    judge_family = infer_model_family(judge_model)
    return {
        "preset": preset_key,
        "proposers": proposers,
        "judge": {
            "model": judge_model,
            "profile": judge_profile,
            "family": judge_family,
        },
    }


def supports_vision(
    model: str | None,
    *,
    catalog: dict[str, Any] | None = None,
    config: FlockConfig | None = None,
) -> bool:
    """Return True if *model* (or role) supports image/vision inputs."""
    if not model or not str(model).strip():
        return True
    norm = model.strip().lower().replace("-", "_")
    if config is not None and norm in config.roles:
        ov = config.roles[norm]
        if ov.supports_vision is not None:
            return bool(ov.supports_vision)
        if ov.model:
            model = ov.model

    cat_entry = _find_catalog_entry(model, catalog)
    if cat_entry and isinstance(cat_entry.get("supports_vision"), bool):
        return bool(cat_entry["supports_vision"])
    return _infer_vision_default(model)


def is_text_only_model(
    model: str | None,
    *,
    catalog: dict[str, Any] | None = None,
    config: FlockConfig | None = None,
) -> bool:
    """Return True if *model* does not support native image/vision inputs."""
    return not supports_vision(model, catalog=catalog, config=config)


def check_modality_compatibility(
    model: str | None,
    *,
    has_images: bool = False,
    catalog: dict[str, Any] | None = None,
    config: FlockConfig | None = None,
) -> str | None:
    """Return a warning message if *has_images* is True and *model* is text-only."""
    if not has_images or not model:
        return None
    if is_text_only_model(model, catalog=catalog, config=config):
        return (
            f"Modality guardrail: model {model!r} is text-only (supports_vision=False) "
            "and cannot process image inputs. Select a vision-capable model."
        )
    return None


def check_prompt_budget(
    model: str | None,
    prompt: str,
    *,
    catalog: dict[str, Any] | None = None,
    config: FlockConfig | None = None,
    chars_per_token: float = 4.0,
    context_headroom_ratio: float = 0.75,
) -> str | None:
    """Warn if *prompt* exceeds configured char limit or safe context window headroom."""
    if not model or not prompt:
        return None
    n_chars = len(prompt)
    norm = model.strip().lower().replace("-", "_")

    max_chars: int | None = None
    context_length: int | None = None

    if config is not None and norm in config.roles:
        ov = config.roles[norm]
        max_chars = ov.max_prompt_chars
        context_length = ov.context_length
        if ov.model:
            model = ov.model

    if max_chars is not None and n_chars > max_chars:
        return (
            f"Prompt budget guardrail: prompt is {n_chars:,} chars for {model!r} "
            f"(configured limit <= {max_chars:,} chars)."
        )

    if context_length is None:
        cat_entry = _find_catalog_entry(model, catalog)
        if cat_entry and isinstance(cat_entry.get("context_length"), int):
            context_length = int(cat_entry["context_length"])

    if context_length and context_length > 0:
        est_tokens = int(n_chars / max(1.0, float(chars_per_token)))
        safe_tokens = int(context_length * context_headroom_ratio)
        if est_tokens > safe_tokens:
            return (
                f"Prompt budget guardrail: prompt (~{est_tokens:,} tokens, {n_chars:,} chars) "
                f"exceeds {int(context_headroom_ratio * 100)}% of {model!r}'s context window "
                f"({context_length:,} tokens)."
            )
    return None


def validate_reasoning_effort(
    model: str | None,
    reasoning: str | None,
    *,
    config: FlockConfig | None = None,
) -> None:
    """Fail fast if *reasoning* is invalid or unsupported by *model*."""
    if not reasoning or not str(reasoning).strip():
        return
    eff = str(reasoning).strip().lower()
    if eff not in VALID_REASONING_EFFORTS:
        allowed_all = ", ".join(VALID_REASONING_EFFORTS)
        raise ValueError(
            f"Unsupported reasoning effort {reasoning!r}. Expected one of: {allowed_all}."
        )

    if not model:
        return
    key = model.strip().lower()
    norm = key.replace("-", "_")

    if config is not None and norm in config.roles and config.roles[norm].model:
        key = config.roles[norm].model.strip().lower()

    for pattern, allowed in _KNOWN_REASONING_CONSTRAINTS.items():
        if key == pattern or key.endswith(f"/{pattern}"):
            if eff not in allowed:
                raise ValueError(
                    f"Unsupported reasoning effort {reasoning!r} for {model!r}. "
                    f"Supported values: {', '.join(allowed)}."
                )
            break
