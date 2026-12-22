"""Tests for config discovery, flock.toml loading/generation, catalog redaction, and cross-family roles."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hermes_flock.catalog import (
    is_sensitive_key,
    list_all_models,
    list_profiles,
    load_profile_catalog,
    resolve_profile_and_model,
    sanitize_url,
    strip_secrets,
)
from hermes_flock.config import (
    _parse_toml_fallback,
    default_hermes_home,
    discover_config_file,
    generate_starter_config,
    load_config,
    parse_toml_text,
    write_starter_config,
)
from hermes_flock.roles import (
    CORE_ROLES,
    build_role_matrix,
    check_modality_compatibility,
    check_prompt_budget,
    infer_model_family,
    list_roles,
    pick_cross_family_panel,
    pick_cross_family_verifier,
    resolve_model_or_role,
    resolve_role,
    supports_vision,
    validate_reasoning_effort,
)


def test_config_discovery_and_toml_loading(
    isolated_env: dict[str, Path],
    tmp_path: Path,
) -> None:
    assert default_hermes_home() == isolated_env["hermes_home"]

    project_dir = tmp_path / "workspace" / "subpkg"
    project_dir.mkdir(parents=True)
    toml_path = tmp_path / "workspace" / "flock.toml"
    toml_content = """\
# Comment line
default_profile = "lab"
backend = "mock"
timeout_seconds = 180

[worktree]
symlink_deps = [".venv", "node_modules"]
copy_files = [".env", ".env.local"]
auto_cleanup_losers = true

[roles.builder]
model = "gpt-5"
profile = "default"
max_prompt_chars = 50000
supports_vision = true

[roles.verifier]
model = "deepseek-r1"
supports_vision = false
reasoning = "high"

[presets.council_balanced]
proposers = ["claude-opus-4", "gpt-5", "deepseek-r1"]
judge = "gemini-2.5-pro"
"""
    toml_path.write_text(toml_content, encoding="utf-8")

    # Test both stdlib/active parser and explicit Python 3.10 pure-Python fallback parser
    parsed_main = parse_toml_text(toml_content)
    parsed_fb = _parse_toml_fallback(toml_content)
    assert parsed_fb == parsed_main

    discovered = discover_config_file(project_dir)
    assert discovered == toml_path.resolve()

    cfg = load_config(cwd=project_dir)
    assert cfg.default_profile == "lab"
    assert cfg.backend == "mock"
    assert cfg.timeout_seconds == 180.0
    assert cfg.worktree.symlink_deps == [".venv", "node_modules"]
    assert cfg.worktree.copy_files == [".env", ".env.local"]
    assert cfg.worktree.auto_cleanup_losers is True
    assert cfg.roles["builder"].model == "gpt-5"
    assert cfg.roles["builder"].max_prompt_chars == 50000
    assert cfg.roles["verifier"].supports_vision is False
    assert cfg.presets["council_balanced"]["judge"] == "gemini-2.5-pro"


def test_starter_config_generation_and_overwrite_guard(
    synthetic_hermes_home: dict[str, Any],
    tmp_path: Path,
) -> None:
    catalog = list_all_models(
        local_home=synthetic_hermes_home["local_home"],
        roaming_dir=synthetic_hermes_home["roaming_dir"],
    )
    starter = generate_starter_config(catalog)
    parsed = parse_toml_text(starter)
    assert parsed["default_profile"] == "default"
    assert "worktree" in parsed
    assert "roles" in parsed

    dest = tmp_path / "generated" / "flock.toml"
    written = write_starter_config(dest, catalog=catalog, overwrite=False)
    assert written.is_file()
    loaded = load_config(written)
    assert loaded.default_profile == "default"

    with pytest.raises(FileExistsError):
        write_starter_config(dest, catalog=catalog, overwrite=False)

    overwritten = write_starter_config(dest, catalog=catalog, overwrite=True)
    assert overwritten == written


def test_catalog_discovery_and_strict_credential_redaction(
    synthetic_hermes_home: dict[str, Any],
) -> None:
    home = synthetic_hermes_home["local_home"]
    roaming = synthetic_hermes_home["roaming_dir"]

    assert is_sensitive_key("api_key")
    assert is_sensitive_key("CLIENT_SECRET")
    assert is_sensitive_key("bearer_token")
    assert is_sensitive_key("user_password")
    assert is_sensitive_key("auth_header")
    assert is_sensitive_key("cookie_jar")
    assert is_sensitive_key("credential_blob")
    assert not is_sensitive_key("model_id")
    assert not is_sensitive_key("context_length")

    scrubbed_url = sanitize_url("https://alice:pw123@api.example.com/v1?api_key=abc&token=xyz&ok=1")
    assert "alice" not in scrubbed_url
    assert "pw123" not in scrubbed_url
    assert "abc" not in scrubbed_url
    assert "xyz" not in scrubbed_url
    assert "[REDACTED]" in scrubbed_url
    assert "ok=1" in scrubbed_url

    nested = strip_secrets(
        {
            "model": "gpt-5",
            "api_key": "secret1",
            "nested": {"auth_token": "secret2", "base_url": "https://u:p@host/v1?secret=s"},
        }
    )
    assert "api_key" not in nested
    assert "auth_token" not in nested["nested"]
    assert "u:p@" not in nested["nested"]["base_url"]

    profiles = list_profiles(local_home=home, roaming_dir=roaming)
    names = [p["name"] for p in profiles]
    assert names == ["default", "lab"]
    assert profiles[0]["is_active"] is True
    assert profiles[1]["is_active"] is False

    full = list_all_models(include_cached=True, local_home=home, roaming_dir=roaming)
    serialized = json.dumps(full)
    forbidden_secrets = (
        "sk-secret-top-level-key",
        "sk-ant-should-never-appear",
        "tok-should-never-appear",
        "sec-should-never-appear",
        "hidden-password",
        "bearer-should-never-appear",
        "hidden-cookie",
        "cred-never-appear",
        "alias-secret-leak",
        "fallback-secret-leak",
        "delegate-secret-leak",
        "gcp-secret-never-appear",
        "supersecret",
        "leakme",
        "topsecret",
    )
    for secret in forbidden_secrets:
        assert secret not in serialized, f"Credential leaked in catalog: {secret}"

    # Verify context_length and supports_vision metadata preserved
    by_id = {m["model_id"]: m for m in full["all_models"]}
    assert by_id["claude-opus-4"]["context_length"] == 200_000
    assert by_id["claude-opus-4"]["supports_vision"] is True
    assert by_id["deepseek-r1"]["context_length"] == 128_000
    assert by_id["deepseek-r1"]["supports_vision"] is False
    assert by_id["gemini-2.5-pro"]["context_length"] == 1_000_000

    # Cross-profile auto-routing resolves aliases on secondary profile 'lab'
    prof, model, _prov, meta = resolve_profile_and_model(
        "grok-lab",
        profile="auto",
        local_home=home,
        roaming_dir=roaming,
    )
    assert prof == "lab"
    assert model == "grok-lab"
    assert meta["auto_routed_profile"] is True

    # Cached models discovery works when requested
    def_cat = load_profile_catalog(
        "default",
        include_cached_models=True,
        search="gemini",
        local_home=home,
        roaming_dir=roaming,
    )
    assert "google_ai" in def_cat["cached_provider_models"]
    assert "gemini-2.5-pro" in def_cat["cached_provider_models"]["google_ai"]["models"]


@pytest.mark.parametrize(
    ("model", "provider", "base_url", "expected"),
    [
        ("claude-opus-4", None, None, "anthropic"),
        ("claude-3-7-sonnet", None, None, "anthropic"),
        ("gpt-5", None, None, "openai"),
        ("o3-mini", None, None, "openai"),
        ("gemini-2.5-pro", None, None, "google"),
        ("deepseek-r1", None, None, "deepseek"),
        ("grok-3", None, None, "xai"),
        ("llama-3.3-70b", None, None, "meta"),
        ("codestral-latest", None, None, "mistral"),
        ("qwen-2.5-coder", None, None, "qwen"),
        ("ollama/llama3.2", None, None, "local"),
        ("my-custom-alias", "ollama", None, "local"),
        ("my-local-model", None, "http://127.0.0.1:11434/v1", "local"),
        ("opaque-alias", "anthropic", None, "anthropic"),
        ("opaque-alias", "xai", None, "xai"),
        ("mystery-model", None, None, "other"),
    ],
)
def test_dynamic_family_inference(
    model: str,
    provider: str | None,
    base_url: str | None,
    expected: str,
) -> None:
    assert infer_model_family(model, provider=provider, base_url=base_url) == expected


def test_role_matrix_and_guaranteed_cross_family_verifier(
    synthetic_hermes_home: dict[str, Any],
) -> None:
    catalog = list_all_models(
        local_home=synthetic_hermes_home["local_home"],
        roaming_dir=synthetic_hermes_home["roaming_dir"],
    )
    matrix = build_role_matrix(catalog)
    for role_name in CORE_ROLES:
        assert role_name in matrix

    # Verifier MUST be a different family from builder whenever >=2 families exist
    assert matrix["verifier"].family != matrix["builder"].family

    # Check pick_cross_family_verifier across each builder family
    for builder_model, builder_fam in [
        ("claude-opus-4", "anthropic"),
        ("gpt-5", "openai"),
        ("deepseek-r1", "deepseek"),
        ("gemini-2.5-pro", "google"),
        ("grok-3", "xai"),
    ]:
        ver_model, _ver_prof = pick_cross_family_verifier([builder_model], catalog=catalog)
        # Resolve actual model ID via catalog when alias is returned
        ver_entry = next(
            (
                m
                for m in catalog["all_models"]
                if m.get("alias") == ver_model or m.get("model_id") == ver_model
            ),
            None,
        )
        ver_fam = infer_model_family(
            ver_entry["model_id"] if ver_entry else ver_model,
            provider=ver_entry["provider"] if ver_entry else None,
        )
        assert ver_fam != builder_fam, f"Verifier {ver_model} matched builder family {builder_fam}"

    # Require vision must skip text-only deepseek-r1
    vis_model, _ = pick_cross_family_verifier(
        ["claude-opus-4"],
        catalog=catalog,
        require_vision=True,
    )
    assert supports_vision(vis_model, catalog=catalog) is True

    # Cross-family panel maximizes distinct families
    panel = pick_cross_family_panel(preset="balanced", catalog=catalog)
    prop_families = {p["family"] for p in panel["proposers"]}
    assert len(panel["proposers"]) == 3
    assert len(prop_families) == 3

    # Roles listing and resolution
    roles_out = list_roles(catalog=catalog)
    assert len(roles_out) >= len(CORE_ROLES)
    spec = resolve_role("architect", catalog=catalog)
    assert spec.role == "architect"
    resolved_model, _prof, resolved_role = resolve_model_or_role("builder", catalog=catalog)
    assert resolved_role == "builder"
    assert resolved_model == matrix["builder"].model


def test_modality_prompt_budget_and_reasoning_guardrails(
    synthetic_hermes_home: dict[str, Any],
    tmp_path: Path,
) -> None:
    catalog = list_all_models(
        local_home=synthetic_hermes_home["local_home"],
        roaming_dir=synthetic_hermes_home["roaming_dir"],
    )

    # Vision check warns on text-only deepseek-r1 when images present
    warn_vis = check_modality_compatibility("deepseek-r1", has_images=True, catalog=catalog)
    assert warn_vis is not None
    assert "text-only" in warn_vis.lower()
    assert check_modality_compatibility("claude-opus-4", has_images=True, catalog=catalog) is None
    assert check_modality_compatibility("deepseek-r1", has_images=False, catalog=catalog) is None

    # Prompt budget warns when exceeding 75% context window headroom
    huge_prompt = "x" * 500_000  # ~125K tokens > 75% of deepseek-r1's 128K window
    warn_budget = check_prompt_budget("deepseek-r1", huge_prompt, catalog=catalog)
    assert warn_budget is not None
    assert "Prompt budget guardrail" in warn_budget
    assert check_prompt_budget("deepseek-r1", "small prompt", catalog=catalog) is None

    # Explicit max_prompt_chars override in flock.toml triggers guardrail
    cfg_path = tmp_path / "budget.toml"
    cfg_path.write_text(
        '[roles.builder]\nmodel = "gpt-5"\nmax_prompt_chars = 50\n',
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    warn_cfg = check_prompt_budget("builder", "a" * 80, catalog=catalog, config=cfg)
    assert warn_cfg is not None
    assert "50" in warn_cfg

    # Reasoning effort validation
    validate_reasoning_effort("deepseek-r1", "high")
    validate_reasoning_effort("o3-mini", "medium")
    with pytest.raises(ValueError, match="Unsupported reasoning effort"):
        validate_reasoning_effort("deepseek-r1", "low")
    with pytest.raises(ValueError, match="Unsupported reasoning effort"):
        validate_reasoning_effort("gpt-5", "turbo-invalid")
