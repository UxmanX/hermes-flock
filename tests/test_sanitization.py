"""Repository sanitization, manifest parity, MCP Registry compliance, and asset integrity tests."""

from __future__ import annotations

import json
import re
import struct
from pathlib import Path

from hermes_flock.config import parse_toml_text

REPO_ROOT = Path(__file__).resolve().parent.parent

SKIP_DIRS = {
    ".git",
    "dist",
    "build",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "node_modules",
}
SKIP_SUFFIXES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".ico",
    ".webp",
    ".whl",
    ".tar",
    ".gz",
    ".zip",
    ".pyc",
    ".pyo",
    ".db",
}

FORBIDDEN_CASE_INSENSITIVE = (
    "assa",
    "abloy",
    "besam",
    "usmsal",
    "onedrive",
    "aa-openai",
    "aa-centrios",
    "aa-foundry",
    "hid-chennai",
    "sol61",
    "sol62",
    "gpt-6-",
    "sobeys",
    "loblaw",
    "@gmail.com",
    "assaabloy",
    "claude_bridge",
)

# Files allowed to mention author name "Usman Saleem" in copyright/author metadata
AUTHOR_ALLOWED_REL_PATHS = {
    "LICENSE",
    "pyproject.toml",
    "README.md",
    "glama.json",
    ".claude-plugin/plugin.json",
    ".claude-plugin/marketplace.json",
    "plugins/antigravity-sidecar/plugin.json",
    "CONTRIBUTING.md",
}

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _iter_repo_text_files() -> list[Path]:
    files: list[Path] = []
    for path in sorted(REPO_ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(REPO_ROOT).parts
        if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in rel_parts):
            continue
        if path.suffix.lower() in SKIP_SUFFIXES:
            continue
        # Skip this test file itself because it contains the forbidden pattern list
        if path.resolve() == Path(__file__).resolve():
            continue
        files.append(path)
    return files


def test_zero_corporate_or_personal_leaks_across_repo() -> None:
    violations: list[str] = []
    usman_re = re.compile(r"usman", re.IGNORECASE)
    author_re = re.compile(r"Usman Saleem")

    for fpath in _iter_repo_text_files():
        rel = fpath.relative_to(REPO_ROOT).as_posix()
        raw = fpath.read_bytes()
        if b"\x00" in raw[:4096]:
            continue
        text = raw.decode("utf-8", errors="replace")
        low = text.lower()

        for token in FORBIDDEN_CASE_INSENSITIVE:
            if token in low:
                violations.append(f"{rel}: contains forbidden token {token!r}")

        # Strict check on 'usman': only exact "Usman Saleem" allowed in author/copyright files
        cleaned_for_usman = author_re.sub("", text) if rel in AUTHOR_ALLOWED_REL_PATHS else text
        if usman_re.search(cleaned_for_usman):
            violations.append(f"{rel}: contains unauthorized 'usman' occurrence")

    assert not violations, "Sanitization failures:\n" + "\n".join(violations)


def test_mcp_registry_manifests_readme_and_skill_parity() -> None:
    pyproject = parse_toml_text((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    pkg_version = str(pyproject["project"]["version"])
    assert pkg_version == "0.1.0"

    server_json = json.loads((REPO_ROOT / "server.json").read_text(encoding="utf-8"))
    assert server_json["name"] == "io.github.UxmanX/hermes-flock"
    assert len(server_json["description"]) <= 100
    assert server_json["version"] == pkg_version
    assert server_json["packages"][0]["version"] == pkg_version

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "<!-- mcp-name: io.github.UxmanX/hermes-flock -->" in readme
    assert "https://raw.githubusercontent.com/UxmanX/hermes-flock/main/docs/assets/flock_board_showcase.png" in readme
    assert "https://raw.githubusercontent.com/UxmanX/hermes-flock/main/docs/assets/topologies_overview.png" in readme
    assert "https://glama.ai/mcp/servers/UxmanX/hermes-flock" in readme

    root_skill = (REPO_ROOT / "SKILL.md").read_bytes()
    nested_skill = (REPO_ROOT / "skills" / "hermes-flock" / "SKILL.md").read_bytes()
    assert root_skill == nested_skill, "SKILL.md and skills/hermes-flock/SKILL.md are not byte-for-byte identical"
    assert len(root_skill) > 500


def test_visual_showcase_png_assets_are_valid() -> None:
    for rel in (
        "docs/assets/flock_board_showcase.png",
        "docs/assets/topologies_overview.png",
    ):
        asset = REPO_ROOT / rel
        assert asset.is_file(), f"Missing visual showcase asset: {rel}"
        data = asset.read_bytes()
        assert data[:8] == PNG_MAGIC, f"Invalid PNG header in {rel}"
        assert len(data) > 20_000, f"PNG asset suspiciously small ({len(data)} bytes): {rel}"
        # Parse IHDR width and height (big-endian unsigned ints at bytes 16..24)
        width, height = struct.unpack(">II", data[16:24])
        assert width >= 1280 and height >= 720, f"Unexpected PNG resolution {width}x{height} for {rel}"
