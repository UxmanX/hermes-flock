"""Read-only Hermes profile discovery, sanitized model catalog, and cross-profile routing.

Reads Hermes profile configuration (``config.yaml``, ``provider_models_cache.json``,
and ``active-profile.json``) strictly read-only. Never reads ``.env``, ``auth.json``,
or ``vault/``, and strips all credential fields via strict substring redaction.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import yaml

from .config import default_hermes_home, default_roaming_dir

SENSITIVE_KEY_SUBSTRINGS = (
    "key",
    "secret",
    "token",
    "password",
    "passwd",
    "auth",
    "cookie",
    "credential",
)

_SENSITIVE_QUERY_RE = re.compile(
    r"((?:^|&)(?:[^=&]*(?:key|secret|token|password|passwd|auth|cookie|credential)[^=&]*)=)[^&]*",
    re.IGNORECASE,
)


@dataclass
class ModelEntry:
    """Normalized, secret-free model record discovered from a Hermes profile."""

    model_id: str
    alias: str | None = None
    profile: str = "default"
    provider: str = ""
    base_url: str = ""
    context_length: int | None = None
    supports_vision: bool | None = None
    is_default: bool = False
    source: str = "declared"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_sensitive_key(key: str) -> bool:
    """Return True if *key* matches any credential/secret substring."""
    kl = str(key).strip().lower()
    return any(sub in kl for sub in SENSITIVE_KEY_SUBSTRINGS)


def sanitize_url(url: str) -> str:
    """Strip embedded userinfo passwords and sensitive query parameters from a URL."""
    raw = str(url or "").strip()
    if not raw:
        return ""
    try:
        parts = urlsplit(raw)
        netloc = parts.netloc
        if "@" in netloc:
            netloc = netloc.rsplit("@", 1)[1]
        query = _SENSITIVE_QUERY_RE.sub(r"\1[REDACTED]", parts.query)
        return urlunsplit((parts.scheme, netloc, parts.path, query, parts.fragment))
    except Exception:
        return raw


def strip_secrets(obj: Any) -> Any:
    """Recursively remove keys matching sensitive credential substrings and scrub URLs."""
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            ks = str(k)
            if is_sensitive_key(ks):
                continue
            if ks.lower() in ("base_url", "url", "endpoint") and isinstance(v, str):
                cleaned[ks] = sanitize_url(v)
            else:
                cleaned[ks] = strip_secrets(v)
        return cleaned
    if isinstance(obj, list):
        return [strip_secrets(v) for v in obj]
    return obj


def _extract_context_length(meta: dict[str, Any] | None) -> int | None:
    if not isinstance(meta, dict):
        return None
    for field_name in ("context_length", "context_window", "max_context_tokens", "max_tokens_context"):
        val = meta.get(field_name)
        if val is not None and str(val).strip():
            try:
                parsed = int(val)
                if parsed > 0:
                    return parsed
            except (TypeError, ValueError):
                continue
    return None


def _extract_supports_vision(meta: dict[str, Any] | None) -> bool | None:
    if not isinstance(meta, dict):
        return None
    for field_name in ("supports_vision", "vision", "multimodal"):
        val = meta.get(field_name)
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            low = val.strip().lower()
            if low in ("true", "yes", "1"):
                return True
            if low in ("false", "no", "0"):
                return False
    return None


def get_active_profile(roaming_dir: Path | None = None) -> str:
    """Return the active Hermes profile name from ``active-profile.json`` if present."""
    rdir = roaming_dir or default_roaming_dir()
    ap_file = rdir / "active-profile.json"
    if ap_file.exists():
        try:
            data = json.loads(ap_file.read_text(encoding="utf-8", errors="replace"))
            if isinstance(data, dict):
                default_route = data.get("defaultRoute") or {}
                if isinstance(default_route, dict) and default_route.get("profile"):
                    return str(default_route["profile"]).strip()
                conn_profiles = data.get("connectionProfiles") or {}
                if isinstance(conn_profiles, dict) and conn_profiles.get("local"):
                    return str(conn_profiles["local"]).strip()
                if data.get("activeProfile"):
                    return str(data["activeProfile"]).strip()
        except Exception:
            pass
    return "default"


def _is_valid_profile_dir(path: Path) -> bool:
    return path.is_dir() and ((path / "config.yaml").exists() or (path / "state.db").exists())


def list_profiles(
    local_home: Path | None = None,
    roaming_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Discover all Hermes profiles (``default`` + named profiles under ``profiles/``)."""
    home = local_home or default_hermes_home()
    active = get_active_profile(roaming_dir)
    profiles: list[dict[str, Any]] = []

    if _is_valid_profile_dir(home):
        profiles.append(
            {
                "name": "default",
                "is_active": active == "default",
                "home_dir": str(home),
                "config_path": str(home / "config.yaml"),
                "state_db_path": str(home / "state.db"),
            }
        )

    profiles_root = home / "profiles"
    if profiles_root.is_dir():
        for entry in sorted(profiles_root.iterdir(), key=lambda p: p.name.lower()):
            if _is_valid_profile_dir(entry):
                profiles.append(
                    {
                        "name": entry.name,
                        "is_active": active == entry.name,
                        "home_dir": str(entry),
                        "config_path": str(entry / "config.yaml"),
                        "state_db_path": str(entry / "state.db"),
                    }
                )
    return profiles


def get_profile_home(profile: str, local_home: Path | None = None) -> Path:
    """Resolve and validate the home directory for a Hermes profile."""
    home = local_home or default_hermes_home()
    name = (profile or "default").strip()
    if name == "default":
        if not _is_valid_profile_dir(home):
            raise ValueError(f"Default Hermes home directory not found: {home}")
        return home
    if not name or any(ch in name for ch in ("/", "\\", "..")):
        raise ValueError(f"Invalid Hermes profile name: {profile!r}")
    candidate = home / "profiles" / name
    if not _is_valid_profile_dir(candidate):
        available = [p["name"] for p in list_profiles(local_home=home)]
        raise ValueError(f"Unknown Hermes profile {profile!r}. Available profiles: {available}")
    return candidate


def _safe_load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8", errors="replace"))
    return raw if isinstance(raw, dict) else {}


def load_profile_catalog(
    profile: str,
    *,
    include_cached_models: bool = False,
    search: str | None = None,
    limit: int = 50,
    local_home: Path | None = None,
    roaming_dir: Path | None = None,
) -> dict[str, Any]:
    """Return sanitized model, alias, provider, plugin, and delegation metadata for one profile."""
    home = local_home or default_hermes_home()
    p_home = get_profile_home(profile, local_home=home)
    cfg = _safe_load_yaml(p_home / "config.yaml")
    active = get_active_profile(roaming_dir)

    model_cfg = cfg.get("model") if isinstance(cfg.get("model"), dict) else {}
    agent_cfg = cfg.get("agent") if isinstance(cfg.get("agent"), dict) else {}
    raw_providers = cfg.get("providers") if isinstance(cfg.get("providers"), dict) else {}
    raw_aliases = cfg.get("model_aliases") if isinstance(cfg.get("model_aliases"), dict) else {}
    raw_fallbacks = (
        cfg.get("fallback_providers") if isinstance(cfg.get("fallback_providers"), list) else []
    )

    needle = (search or "").strip().lower()
    default_model_str = str(model_cfg.get("default") or "").strip()
    default_provider_str = str(model_cfg.get("provider") or "").strip()

    # Track normalized model capabilities by (provider_lower, model_id_lower) and model_id_lower
    capability_index: dict[str, dict[str, Any]] = {}
    discovered_entries: list[ModelEntry] = []
    seen_entry_keys: set[tuple[str, str, str | None]] = set()

    def _add_entry(entry: ModelEntry) -> None:
        key = (entry.provider.lower(), entry.model_id.lower(), entry.alias.lower() if entry.alias else None)
        if key in seen_entry_keys:
            return
        seen_entry_keys.add(key)
        discovered_entries.append(entry)

    providers_out: dict[str, Any] = {}
    for pname, pdata in raw_providers.items():
        if not isinstance(pdata, dict):
            continue
        pname_str = str(pname)
        base_url = sanitize_url(str(pdata.get("base_url") or ""))
        declared_models: list[str] = []
        model_details: dict[str, dict[str, Any]] = {}

        if isinstance(pdata.get("models"), dict):
            for m_id, m_meta in pdata["models"].items():
                m_str = str(m_id).strip()
                if not m_str:
                    continue
                declared_models.append(m_str)
                if isinstance(m_meta, dict):
                    clean_meta = strip_secrets(m_meta)
                    ctx_len = _extract_context_length(m_meta)
                    vis = _extract_supports_vision(m_meta)
                    if ctx_len is not None:
                        clean_meta["context_length"] = ctx_len
                    if vis is not None:
                        clean_meta["supports_vision"] = vis
                    model_details[m_str] = clean_meta
                    capability_index[m_str.lower()] = {
                        "context_length": ctx_len,
                        "supports_vision": vis,
                        "provider": pname_str,
                        "base_url": base_url,
                    }
        elif isinstance(pdata.get("models"), list):
            for raw_item in pdata["models"]:
                if isinstance(raw_item, dict) and raw_item.get("id"):
                    m_str = str(raw_item["id"]).strip()
                    declared_models.append(m_str)
                    clean_meta = strip_secrets(raw_item)
                    ctx_len = _extract_context_length(raw_item)
                    vis = _extract_supports_vision(raw_item)
                    if ctx_len is not None:
                        clean_meta["context_length"] = ctx_len
                    if vis is not None:
                        clean_meta["supports_vision"] = vis
                    model_details[m_str] = clean_meta
                    capability_index[m_str.lower()] = {
                        "context_length": ctx_len,
                        "supports_vision": vis,
                        "provider": pname_str,
                        "base_url": base_url,
                    }
                elif str(raw_item).strip():
                    declared_models.append(str(raw_item).strip())

        default_p_model = str(pdata.get("model") or "").strip()
        if default_p_model and default_p_model not in declared_models:
            declared_models.insert(0, default_p_model)

        if needle:
            if (
                needle not in pname_str.lower()
                and needle not in str(pdata.get("name") or "").lower()
                and not any(needle in m.lower() for m in declared_models)
            ):
                continue

        entry_out: dict[str, Any] = {
            "name": str(pdata.get("name") or pname_str),
            "api_mode": str(pdata.get("api_mode") or ""),
            "base_url": base_url,
            "default_model": default_p_model,
            "models": declared_models,
        }
        if model_details:
            entry_out["model_details"] = model_details
        providers_out[pname_str] = entry_out

        for m_str in declared_models:
            det = model_details.get(m_str) or {}
            _add_entry(
                ModelEntry(
                    model_id=m_str,
                    alias=None,
                    profile=profile,
                    provider=pname_str,
                    base_url=base_url,
                    context_length=_extract_context_length(det),
                    supports_vision=_extract_supports_vision(det),
                    is_default=(m_str.lower() == default_model_str.lower()),
                    source="provider",
                )
            )

    aliases_out: dict[str, dict[str, Any]] = {}

    def _register_alias(alias_name: str, entry: Any, fallback_provider: str = "") -> None:
        if isinstance(entry, dict) and entry.get("model"):
            model_val = str(entry.get("model") or "").strip()
            prov_val = str(entry.get("provider") or fallback_provider).strip()
            burl_val = sanitize_url(str(entry.get("base_url") or ""))
            ctx_len = _extract_context_length(entry)
            vis = _extract_supports_vision(entry)
        elif isinstance(entry, str) and entry.strip():
            model_val = entry.strip()
            prov_val = fallback_provider
            burl_val = ""
            ctx_len = None
            vis = None
        else:
            return

        cap = capability_index.get(model_val.lower()) or {}
        if ctx_len is None:
            ctx_len = cap.get("context_length")
        if vis is None:
            vis = cap.get("supports_vision")
        if not burl_val:
            burl_val = str(cap.get("base_url") or "")

        item: dict[str, Any] = {
            "model": model_val,
            "provider": prov_val,
            "base_url": burl_val,
        }
        if ctx_len is not None:
            item["context_length"] = ctx_len
        if vis is not None:
            item["supports_vision"] = vis
        item = strip_secrets(item)

        if needle and (
            needle not in alias_name.lower()
            and needle not in model_val.lower()
            and needle not in prov_val.lower()
        ):
            return

        aliases_out[alias_name] = item
        _add_entry(
            ModelEntry(
                model_id=model_val,
                alias=alias_name,
                profile=profile,
                provider=prov_val,
                base_url=burl_val,
                context_length=ctx_len,
                supports_vision=vis,
                is_default=(
                    alias_name.lower() == default_model_str.lower()
                    or model_val.lower() == default_model_str.lower()
                ),
                source="alias",
            )
        )

    for alias, entry in raw_aliases.items():
        _register_alias(str(alias), entry)

    simple_aliases = model_cfg.get("aliases") if isinstance(model_cfg.get("aliases"), dict) else {}
    for alias, entry in simple_aliases.items():
        if str(alias) not in aliases_out:
            _register_alias(str(alias), entry, fallback_provider=default_provider_str)

    if default_model_str:
        cap = capability_index.get(default_model_str.lower()) or {}
        if not needle or needle in default_model_str.lower() or needle in default_provider_str.lower():
            _add_entry(
                ModelEntry(
                    model_id=default_model_str,
                    alias=None,
                    profile=profile,
                    provider=default_provider_str or str(cap.get("provider") or ""),
                    base_url=sanitize_url(str(model_cfg.get("base_url") or cap.get("base_url") or "")),
                    context_length=_extract_context_length(model_cfg) or cap.get("context_length"),
                    supports_vision=_extract_supports_vision(model_cfg)
                    if _extract_supports_vision(model_cfg) is not None
                    else cap.get("supports_vision"),
                    is_default=True,
                    source="default",
                )
            )

    fallbacks_out = [strip_secrets(fb) for fb in raw_fallbacks if isinstance(fb, dict)]

    cached_out: dict[str, dict[str, Any]] = {}
    if include_cached_models:
        cache_path = p_home / "provider_models_cache.json"
        if cache_path.exists():
            try:
                cdata = json.loads(cache_path.read_text(encoding="utf-8", errors="replace"))
                if isinstance(cdata, dict):
                    for cp_name, cp_val in cdata.items():
                        if not isinstance(cp_val, dict) or not isinstance(cp_val.get("models"), list):
                            continue
                        raw_list = cp_val["models"]
                        models: list[str] = []
                        for item in raw_list:
                            if isinstance(item, dict) and item.get("id"):
                                m_id = str(item["id"]).strip()
                                models.append(m_id)
                                _add_entry(
                                    ModelEntry(
                                        model_id=m_id,
                                        profile=profile,
                                        provider=str(cp_name),
                                        context_length=_extract_context_length(item),
                                        supports_vision=_extract_supports_vision(item),
                                        source="cache",
                                    )
                                )
                            elif str(item).strip():
                                models.append(str(item).strip())
                        if needle:
                            models = [
                                m for m in models if needle in m.lower() or needle in str(cp_name).lower()
                            ]
                        if models:
                            cached_out[str(cp_name)] = {
                                "total_matching": len(models),
                                "models": models[: max(1, int(limit))],
                            }
            except Exception:
                pass

    terminal_cfg = cfg.get("terminal") if isinstance(cfg.get("terminal"), dict) else {}
    plugins_cfg = cfg.get("plugins") if isinstance(cfg.get("plugins"), dict) else {}
    enabled_plugins = [str(x) for x in (plugins_cfg.get("enabled") or []) if str(x).strip()]

    delegation_cfg = cfg.get("delegation") if isinstance(cfg.get("delegation"), dict) else {}
    model_map_cfg = (
        (delegation_cfg.get("backends") or {}).get("model_map")
        if isinstance(delegation_cfg.get("backends"), dict)
        else None
    )
    delegation_routes: list[dict[str, Any]] = []
    if isinstance(model_map_cfg, dict) and isinstance(model_map_cfg.get("options"), list):
        for opt in model_map_cfg["options"]:
            if not isinstance(opt, dict) or not opt.get("name"):
                continue
            item = strip_secrets(
                {
                    "name": str(opt.get("name") or ""),
                    "model": str(opt.get("model") or ""),
                    "provider": str(opt.get("provider") or ""),
                    "reasoning_effort": str(opt.get("reasoning_effort") or ""),
                    "description": str(opt.get("description") or ""),
                    "fallback_providers": opt.get("fallback_providers") or [],
                }
            )
            if needle and (
                needle not in item["name"].lower()
                and needle not in item["model"].lower()
                and needle not in item["provider"].lower()
            ):
                continue
            delegation_routes.append(item)
            if item["model"]:
                cap = capability_index.get(item["model"].lower()) or {}
                _add_entry(
                    ModelEntry(
                        model_id=item["model"],
                        alias=item["name"],
                        profile=profile,
                        provider=item["provider"],
                        context_length=cap.get("context_length"),
                        supports_vision=cap.get("supports_vision"),
                        source="delegation",
                    )
                )

    result: dict[str, Any] = {
        "profile": profile,
        "is_active": profile == active,
        "home_dir": str(p_home),
        "default_model": default_model_str,
        "default_provider": default_provider_str,
        "default_cwd": str(terminal_cfg.get("cwd") or ""),
        "reasoning_effort": str(agent_cfg.get("reasoning_effort") or ""),
        "aliases": aliases_out,
        "providers": providers_out,
        "fallback_providers": fallbacks_out,
        "enabled_plugins": enabled_plugins,
        "delegation_default": str(model_map_cfg.get("default") or "")
        if isinstance(model_map_cfg, dict)
        else "",
        "delegation_routes": delegation_routes,
        "models": [e.to_dict() for e in discovered_entries],
    }
    if include_cached_models:
        result["cached_provider_models"] = cached_out
    return result


def _profile_matches_model(
    catalog: dict[str, Any],
    model_str: str,
    provider_str: str | None = None,
) -> str | None:
    """Return match reason if *catalog* explicitly configures *model_str*, else None."""
    ml = model_str.strip().lower()
    pl = (provider_str or "").strip().lower()

    # 1. Exact alias match
    for alias, entry in (catalog.get("aliases") or {}).items():
        if alias.lower() == ml:
            if not pl or str(entry.get("provider") or "").lower() == pl:
                return f"alias:{alias}"

    # 2. Exact match on profile default model
    if (catalog.get("default_model") or "").lower() == ml:
        if not pl or (catalog.get("default_provider") or "").lower() == pl:
            return "default_model"

    # 3. Declared provider models
    for pname, pinfo in (catalog.get("providers") or {}).items():
        if pl and pname.lower() != pl:
            continue
        if (pinfo.get("default_model") or "").lower() == ml or any(
            m.lower() == ml for m in (pinfo.get("models") or [])
        ):
            return f"provider:{pname}"

    # 4. Delegation route name/model match
    for route in catalog.get("delegation_routes") or []:
        if (route.get("name") or "").lower() == ml or (route.get("model") or "").lower() == ml:
            if not pl or (route.get("provider") or "").lower() == pl:
                return f"delegation:{route.get('name')}"

    # 5. Exact match on provider name alone when model omitted
    if pl and pl in {k.lower() for k in (catalog.get("providers") or {}).keys()}:
        return f"provider_only:{pl}"

    return None


def resolve_profile_and_model(
    model: str | None = None,
    profile: str | None = None,
    provider: str | None = None,
    *,
    local_home: Path | None = None,
    roaming_dir: Path | None = None,
) -> tuple[str, str | None, str | None, dict[str, Any]]:
    """Resolve which Hermes profile should execute a requested model/provider.

    When ``profile`` is ``None`` or ``"auto"``, searches the active profile first and then
    every other discovered profile so models and aliases route automatically across profiles.
    """
    home = local_home or default_hermes_home()
    rdir = roaming_dir or default_roaming_dir()
    active = get_active_profile(rdir)
    explicit_profile = (profile or "").strip()

    model_clean = model.strip() if isinstance(model, str) and model.strip() else None
    provider_clean = provider.strip() if isinstance(provider, str) and provider.strip() else None

    if explicit_profile and explicit_profile.lower() != "auto":
        get_profile_home(explicit_profile, local_home=home)
        return (
            explicit_profile,
            model_clean,
            provider_clean,
            {"auto_routed_profile": False, "reason": "explicit", "active_profile": active},
        )

    profiles = list_profiles(local_home=home, roaming_dir=rdir)
    profile_names = [p["name"] for p in profiles]
    if not profile_names:
        return (
            active,
            model_clean,
            provider_clean,
            {"auto_routed_profile": False, "reason": "fallback_no_profiles", "active_profile": active},
        )

    ordered = ([active] if active in profile_names else []) + [
        p for p in profile_names if p != active
    ]

    if model_clean:
        for pname in ordered:
            cat = load_profile_catalog(pname, local_home=home, roaming_dir=rdir)
            reason = _profile_matches_model(cat, model_clean, provider_clean)
            if reason:
                return (
                    pname,
                    model_clean,
                    provider_clean,
                    {
                        "auto_routed_profile": pname != active,
                        "reason": reason,
                        "active_profile": active,
                    },
                )
    elif provider_clean:
        for pname in ordered:
            cat = load_profile_catalog(pname, local_home=home, roaming_dir=rdir)
            if provider_clean.lower() in {k.lower() for k in (cat.get("providers") or {}).keys()} or (
                (cat.get("default_provider") or "").lower() == provider_clean.lower()
            ):
                return (
                    pname,
                    None,
                    provider_clean,
                    {
                        "auto_routed_profile": pname != active,
                        "reason": f"provider:{provider_clean}",
                        "active_profile": active,
                    },
                )

    chosen = active if active in profile_names else profile_names[0]
    return (
        chosen,
        model_clean,
        provider_clean,
        {"auto_routed_profile": False, "reason": "active_default", "active_profile": active},
    )


def list_all_models(
    profile: str | None = None,
    *,
    include_cached: bool = False,
    search: str | None = None,
    limit: int = 50,
    local_home: Path | None = None,
    roaming_dir: Path | None = None,
) -> dict[str, Any]:
    """Aggregate sanitized model, alias, and provider catalogs across one or all profiles."""
    home = local_home or default_hermes_home()
    rdir = roaming_dir or default_roaming_dir()
    active = get_active_profile(rdir)

    if profile and profile.strip().lower() not in ("", "all", "auto"):
        target_names = [profile.strip()]
    else:
        target_names = [p["name"] for p in list_profiles(local_home=home, roaming_dir=rdir)]

    catalogs = [
        load_profile_catalog(
            name,
            include_cached_models=include_cached,
            search=search,
            limit=limit,
            local_home=home,
            roaming_dir=rdir,
        )
        for name in target_names
    ]

    all_models: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str | None]] = set()
    for cat in catalogs:
        for entry in cat.get("models") or []:
            key = (
                str(entry.get("profile") or ""),
                str(entry.get("model_id") or "").lower(),
                str(entry.get("alias")).lower() if entry.get("alias") else None,
            )
            if key not in seen:
                seen.add(key)
                all_models.append(entry)

    return {
        "active_profile": active,
        "profile_count": len(catalogs),
        "profiles": catalogs,
        "all_models": all_models,
    }
