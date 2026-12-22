"""Cross-platform path discovery, binary resolution, and ``flock.toml`` configuration."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

CREATE_NO_WINDOW = 0x08000000
CREATE_NEW_PROCESS_GROUP = 0x00000200

CONFIG_FILENAMES = ("flock.toml", ".hermes-flock.toml")


# ── Cross-Platform Path & Subprocess Helpers ─────────────────────────────────


def hidden_subprocess_kwargs(
    env: dict[str, str] | None = None,
    *,
    new_process_group: bool = False,
) -> dict[str, Any]:
    """Return subprocess keyword arguments enforcing silent execution & UTF-8 I/O.

    On Windows, applies ``CREATE_NO_WINDOW`` and a hidden ``STARTUPINFO`` so child
    processes never flash console windows. On POSIX, optionally starts a new session
    for clean process-group cancellation.
    """
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    merged_env.setdefault("PYTHONUTF8", "1")
    merged_env.setdefault("PYTHONIOENCODING", "utf-8")

    kwargs: dict[str, Any] = {"env": merged_env}
    if sys.platform == "win32":
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow = 0
        flags = CREATE_NO_WINDOW
        if new_process_group:
            flags |= CREATE_NEW_PROCESS_GROUP
        kwargs["creationflags"] = flags
        kwargs["startupinfo"] = si
    elif new_process_group:
        kwargs["start_new_session"] = True
    return kwargs


def _has_hermes_markers(path: Path) -> bool:
    return path.is_dir() and (
        (path / "config.yaml").exists()
        or (path / "state.db").exists()
        or (path / "profiles").is_dir()
    )


def default_hermes_home() -> Path:
    """Discover the Hermes Agent home directory across Windows, macOS, and Linux."""
    env_home = os.environ.get("HERMES_HOME")
    if env_home and env_home.strip():
        return Path(env_home.strip()).expanduser()

    dot_hermes = Path.home() / ".hermes"
    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA")
        win_base = Path(local_app) if local_app else (Path.home() / "AppData" / "Local")
        win_hermes = win_base / "hermes"
        if _has_hermes_markers(win_hermes):
            return win_hermes
        if _has_hermes_markers(dot_hermes):
            return dot_hermes
        return win_hermes

    if _has_hermes_markers(dot_hermes):
        return dot_hermes
    xdg_cfg = os.environ.get("XDG_CONFIG_HOME")
    xdg_hermes = (Path(xdg_cfg).expanduser() if xdg_cfg else (Path.home() / ".config")) / "hermes"
    if _has_hermes_markers(xdg_hermes):
        return xdg_hermes
    return dot_hermes


# Backwards-compatible alias
default_local_home = default_hermes_home


def default_roaming_dir() -> Path:
    """Return the platform directory containing Hermes ``active-profile.json``."""
    env_roam = os.environ.get("HERMES_ROAMING_DIR")
    if env_roam and env_roam.strip():
        return Path(env_roam.strip()).expanduser()

    if sys.platform == "win32":
        app_data = os.environ.get("APPDATA")
        base = Path(app_data) if app_data else (Path.home() / "AppData" / "Roaming")
        return base / "Hermes"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Hermes"
    xdg_cfg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg_cfg).expanduser() if xdg_cfg else (Path.home() / ".config")
    return base / "hermes"


def default_state_dir() -> Path:
    """Return the default state directory for ``hermes-flock`` metadata and worktrees."""
    env_dir = os.environ.get("HERMES_FLOCK_STATE_DIR")
    if env_dir and env_dir.strip():
        return Path(env_dir.strip()).expanduser()

    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA")
        base = Path(local_app) if local_app else (Path.home() / "AppData" / "Local")
        return base / "hermes-flock"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "hermes-flock"
    xdg_state = os.environ.get("XDG_STATE_HOME")
    base = Path(xdg_state).expanduser() if xdg_state else (Path.home() / ".local" / "state")
    return base / "hermes-flock"


def default_state_path() -> Path:
    """Return the path to ``flock_state.json``."""
    override = os.environ.get("HERMES_FLOCK_STATE_PATH")
    if override and override.strip():
        return Path(override.strip()).expanduser()
    return default_state_dir() / "flock_state.json"


def default_live_path(state_path: Path | None = None) -> Path:
    """Return the path to ``flock_live.json``."""
    override = os.environ.get("HERMES_FLOCK_LIVE_PATH")
    if override and override.strip():
        return Path(override.strip()).expanduser()
    if state_path is not None:
        return Path(state_path).with_name("flock_live.json")
    return default_state_dir() / "flock_live.json"


def default_worktree_dir(state_path: Path | None = None) -> Path:
    """Return the default root directory for isolated git worktrees."""
    override = os.environ.get("HERMES_FLOCK_WORKTREE_DIR")
    if override and override.strip():
        return Path(override.strip()).expanduser()
    if state_path is not None:
        return Path(state_path).parent / "worktrees"
    return default_state_dir() / "worktrees"


def is_mock_env_enabled() -> bool:
    """Return True if ``HERMES_FLOCK_MOCK`` enables deterministic mock execution."""
    val = (os.environ.get("HERMES_FLOCK_MOCK") or "").strip().lower()
    return val in ("1", "true", "yes", "on")


def find_hermes_exe(override: str | None = None) -> str:
    """Locate the Hermes CLI executable across Windows, macOS, and Linux."""
    if override and str(override).strip():
        p = Path(str(override).strip()).expanduser()
        if p.exists():
            return str(p)
        found_override = shutil.which(str(override).strip())
        if found_override:
            return found_override
        raise FileNotFoundError(f"Configured Hermes executable not found: {override!r}")

    env_exe = os.environ.get("HERMES_EXE")
    if env_exe and env_exe.strip():
        ep = Path(env_exe.strip()).expanduser()
        if ep.exists():
            return str(ep)
        found_env = shutil.which(env_exe.strip())
        if found_env:
            return found_env

    candidates = (
        ("hermes", "hermes.exe", "hermes-agent", "hermes-agent.exe")
        if sys.platform == "win32"
        else ("hermes", "hermes-agent")
    )
    for name in candidates:
        found = shutil.which(name)
        if found:
            return found

    fallback_paths: list[Path] = []
    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        win_apps = Path(local_app) / "Microsoft" / "WindowsApps"
        fallback_paths.extend(
            [
                win_apps / "hermes.exe",
                win_apps / "hermes.EXE",
                win_apps / "hermes-agent.exe",
                Path.home() / ".local" / "bin" / "hermes.exe",
                Path.home() / ".local" / "bin" / "hermes-agent.exe",
            ]
        )
    else:
        fallback_paths.extend(
            [
                Path.home() / ".local" / "bin" / "hermes",
                Path.home() / ".local" / "bin" / "hermes-agent",
                Path("/opt/homebrew/bin/hermes"),
                Path("/usr/local/bin/hermes"),
            ]
        )

    for fp in fallback_paths:
        if fp.exists():
            return str(fp)

    raise FileNotFoundError(
        "Hermes CLI executable not found on PATH or standard install locations. "
        "Install Hermes Agent, set HERMES_EXE, or pass --mock / HERMES_FLOCK_MOCK=1."
    )


# ── Pure-Python TOML Fallback (Python 3.10 Compatibility) ────────────────────


def _strip_toml_comment(line: str) -> str:
    in_double = False
    in_single = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "'" and not in_double:
            in_single = not in_single
        elif ch == "#" and not in_double and not in_single:
            return line[:idx]
    return line


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    items: list[str] = []
    buf: list[str] = []
    depth_brack = 0
    depth_brace = 0
    in_double = False
    in_single = False
    escaped = False
    for ch in text:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if ch == "\\" and in_double:
            buf.append(ch)
            escaped = True
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
            continue
        if not in_double and not in_single:
            if ch == "[":
                depth_brack += 1
            elif ch == "]":
                depth_brack -= 1
            elif ch == "{":
                depth_brace += 1
            elif ch == "}":
                depth_brace -= 1
            elif ch == sep and depth_brack == 0 and depth_brace == 0:
                piece = "".join(buf).strip()
                if piece:
                    items.append(piece)
                buf = []
                continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        items.append(tail)
    return items


def _unescape_basic_string(raw: str) -> str:
    escapes = {
        "n": "\n",
        "r": "\r",
        "t": "\t",
        "b": "\b",
        "f": "\f",
        '"': '"',
        "\\": "\\",
    }
    out: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch == "\\" and i + 1 < n:
            nxt = raw[i + 1]
            if nxt in escapes:
                out.append(escapes[nxt])
                i += 2
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _parse_toml_value(raw: str) -> Any:
    val = raw.strip()
    if not val:
        raise ValueError("Empty TOML value")
    if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
        return _unescape_basic_string(val[1:-1])
    if len(val) >= 2 and val[0] == "'" and val[-1] == "'":
        return val[1:-1]
    if val == "true":
        return True
    if val == "false":
        return False
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_toml_value(part) for part in _split_top_level(inner, ",")]
    if val.startswith("{") and val.endswith("}"):
        inner = val[1:-1].strip()
        if not inner:
            return {}
        table: dict[str, Any] = {}
        for part in _split_top_level(inner, ","):
            if "=" not in part:
                raise ValueError(f"Invalid inline table entry: {part!r}")
            k_raw, v_raw = part.split("=", 1)
            key = _parse_toml_key_part(k_raw.strip())
            table[key] = _parse_toml_value(v_raw.strip())
        return table
    num_clean = val.replace("_", "")
    if re.fullmatch(r"[+-]?\d+", num_clean):
        return int(num_clean)
    if re.fullmatch(r"[+-]?(?:\d+\.\d*|\d*\.\d+|\d+)(?:[eE][+-]?\d+)?", num_clean):
        return float(num_clean)
    raise ValueError(f"Unsupported TOML value syntax: {raw!r}")


def _parse_toml_key_part(part: str) -> str:
    p = part.strip()
    if len(p) >= 2 and p[0] == '"' and p[-1] == '"':
        return _unescape_basic_string(p[1:-1])
    if len(p) >= 2 and p[0] == "'" and p[-1] == "'":
        return p[1:-1]
    return p


def _split_dotted_key(raw: str) -> list[str]:
    return [_parse_toml_key_part(seg) for seg in _split_top_level(raw.strip(), ".")]


def _count_unclosed_delimiters(text: str) -> int:
    depth = 0
    in_double = False
    in_single = False
    escaped = False
    for ch in text:
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "'" and not in_double:
            in_single = not in_single
        elif not in_double and not in_single:
            if ch in "[{":
                depth += 1
            elif ch in "]}":
                depth -= 1
    return depth


def _parse_toml_fallback(text: str) -> dict[str, Any]:
    """Lightweight pure-Python TOML parser for Python 3.10 environments."""
    root: dict[str, Any] = {}
    current: dict[str, Any] = root
    lines = text.splitlines()
    idx = 0
    n = len(lines)

    while idx < n:
        line = _strip_toml_comment(lines[idx]).strip()
        idx += 1
        if not line:
            continue

        if line.startswith("[") and line.endswith("]") and not line.startswith("[["):
            header = line[1:-1].strip()
            parts = _split_dotted_key(header)
            target = root
            for part in parts:
                nxt = target.get(part)
                if nxt is None:
                    nxt = {}
                    target[part] = nxt
                elif not isinstance(nxt, dict):
                    raise ValueError(f"TOML table conflict at {header!r}")
                target = nxt
            current = target
            continue

        if "=" not in line:
            raise ValueError(f"Invalid TOML line {idx}: {line!r}")

        key_raw, val_raw = line.split("=", 1)
        val_buf = val_raw.strip()
        while _count_unclosed_delimiters(val_buf) > 0 and idx < n:
            nxt_line = _strip_toml_comment(lines[idx]).strip()
            idx += 1
            if nxt_line:
                val_buf += " " + nxt_line

        key_parts = _split_dotted_key(key_raw)
        target = current
        for part in key_parts[:-1]:
            nxt = target.get(part)
            if nxt is None:
                nxt = {}
                target[part] = nxt
            target = nxt
        target[key_parts[-1]] = _parse_toml_value(val_buf)

    return root


def parse_toml_text(text: str) -> dict[str, Any]:
    """Parse TOML text using stdlib ``tomllib`` on Python 3.11+ or pure-Python fallback on 3.10."""
    try:
        import tomllib  # type: ignore[import-not-found]

        data = tomllib.loads(text)
        return dict(data) if isinstance(data, dict) else {}
    except ImportError:
        return _parse_toml_fallback(text)


# ── Typed Configuration Models ───────────────────────────────────────────────


class RoleOverrideConfig(BaseModel):
    """Optional per-role model/profile/capability override declared in ``flock.toml``."""

    model: str | None = None
    profile: str | None = None
    provider: str | None = None
    family: str | None = None
    reasoning: str | None = None
    supports_vision: bool | None = None
    max_prompt_chars: int | None = None
    context_length: int | None = None
    fallback_model: str | None = None
    purpose: str | None = None


class WorktreeConfig(BaseModel):
    """Git worktree defaults and dependency hydration settings."""

    base_dir: str | None = None
    symlink_deps: list[str] = Field(default_factory=lambda: [".venv", "node_modules"])
    copy_files: list[str] = Field(default_factory=list)
    auto_cleanup_losers: bool = False


class FlockConfig(BaseModel):
    """Top-level configuration loaded from ``flock.toml`` / ``.hermes-flock.toml`` + env."""

    hermes_home: str | None = None
    hermes_exe: str | None = None
    default_profile: str = "auto"
    backend: str = "hermes"
    state_dir: str | None = None
    timeout_seconds: float = 300.0
    max_turns: int | None = None
    roles: dict[str, RoleOverrideConfig] = Field(default_factory=dict)
    presets: dict[str, dict[str, Any]] = Field(default_factory=dict)
    worktree: WorktreeConfig = Field(default_factory=WorktreeConfig)
    config_path: str | None = None

    def resolved_hermes_home(self) -> Path:
        if self.hermes_home:
            return Path(self.hermes_home).expanduser()
        return default_hermes_home()

    def resolved_state_dir(self) -> Path:
        if self.state_dir:
            return Path(self.state_dir).expanduser()
        return default_state_dir()

    def resolved_worktree_dir(self, state_path: Path | None = None) -> Path:
        if self.worktree.base_dir:
            return Path(self.worktree.base_dir).expanduser()
        return default_worktree_dir(state_path)


def discover_config_file(start_dir: Path | str | None = None) -> Path | None:
    """Locate ``flock.toml`` or ``.hermes-flock.toml`` by env var, upward walk, or user home."""
    env_cfg = os.environ.get("HERMES_FLOCK_CONFIG")
    if env_cfg and env_cfg.strip():
        candidate = Path(env_cfg.strip()).expanduser()
        if candidate.is_file():
            return candidate.resolve()

    base = Path(start_dir).expanduser().resolve() if start_dir else Path.cwd().resolve()
    if base.is_file():
        base = base.parent

    for directory in (base, *base.parents):
        for fname in CONFIG_FILENAMES:
            candidate = directory / fname
            if candidate.is_file():
                return candidate

    for fallback in (
        default_state_dir() / "flock.toml",
        Path.home() / ".hermes-flock.toml",
    ):
        if fallback.is_file():
            return fallback
    return None


def load_config(
    config_path: Path | str | None = None,
    *,
    cwd: Path | str | None = None,
) -> FlockConfig:
    """Load ``FlockConfig`` from TOML (if found) overlaid with environment variables."""
    resolved_path: Path | None = None
    if config_path is not None:
        resolved_path = Path(config_path).expanduser().resolve()
        if not resolved_path.is_file():
            raise FileNotFoundError(f"Flock config file not found: {resolved_path}")
    else:
        resolved_path = discover_config_file(cwd)

    raw_data: dict[str, Any] = {}
    if resolved_path is not None:
        parsed = parse_toml_text(resolved_path.read_text(encoding="utf-8", errors="replace"))
        # Support optional nested [flock] section as well as flat top-level keys
        if isinstance(parsed.get("flock"), dict):
            raw_data.update(parsed["flock"])
        for key, value in parsed.items():
            if key != "flock":
                raw_data[key] = value
        raw_data["config_path"] = str(resolved_path)

    cfg = FlockConfig.model_validate(raw_data)

    # Apply explicit environment variable overrides
    if os.environ.get("HERMES_HOME"):
        cfg.hermes_home = os.environ["HERMES_HOME"].strip()
    if os.environ.get("HERMES_EXE"):
        cfg.hermes_exe = os.environ["HERMES_EXE"].strip()
    if os.environ.get("HERMES_FLOCK_STATE_DIR"):
        cfg.state_dir = os.environ["HERMES_FLOCK_STATE_DIR"].strip()
    if os.environ.get("HERMES_FLOCK_WORKTREE_DIR"):
        cfg.worktree.base_dir = os.environ["HERMES_FLOCK_WORKTREE_DIR"].strip()
    if is_mock_env_enabled():
        cfg.backend = "mock"

    return cfg


def generate_starter_config(catalog: dict[str, Any] | None = None) -> str:
    """Generate a commented starter ``flock.toml`` tailored to discovered Hermes models."""
    default_profile = "auto"
    discovered: list[dict[str, Any]] = []
    if isinstance(catalog, dict):
        if catalog.get("active_profile"):
            default_profile = str(catalog["active_profile"])
        if isinstance(catalog.get("all_models"), list):
            discovered = [m for m in catalog["all_models"] if isinstance(m, dict)]

    # Pick clean starter defaults from discovered models or neutral open-source examples
    def _pick(idx: int, fallback: str) -> str:
        if idx < len(discovered):
            entry = discovered[idx]
            return str(entry.get("alias") or entry.get("model_id") or fallback)
        return fallback

    architect_m = _pick(0, "claude-opus-4")
    builder_m = _pick(1, "gpt-5")
    verifier_m = _pick(2, "deepseek-r1")
    fast_m = _pick(3, "gpt-5-mini")

    return (
        "# hermes-flock configuration\n"
        "# Place this file at ./flock.toml or ~/.hermes-flock.toml\n\n"
        f'default_profile = "{default_profile}"\n'
        'backend = "hermes"  # Set to "mock" (or HERMES_FLOCK_MOCK=1) for zero-API dry runs\n'
        "timeout_seconds = 300\n\n"
        "[worktree]\n"
        'symlink_deps = [".venv", "node_modules"]\n'
        'copy_files = []  # e.g. [".env"]\n'
        "auto_cleanup_losers = false\n\n"
        "# Optional cognitive role overrides (auto-mapped from your Hermes catalog when omitted)\n"
        "[roles.architect]\n"
        f'model = "{architect_m}"\n'
        'profile = "auto"\n\n'
        "[roles.builder]\n"
        f'model = "{builder_m}"\n'
        'profile = "auto"\n\n'
        "[roles.verifier]\n"
        f'model = "{verifier_m}"\n'
        'profile = "auto"\n\n'
        "[roles.fast]\n"
        f'model = "{fast_m}"\n'
        'profile = "auto"\n\n'
        "# Optional preset overrides for council and race topologies\n"
        "[presets.council_balanced]\n"
        f'proposers = ["{architect_m}", "{builder_m}", "{verifier_m}"]\n'
        f'judge = "{verifier_m}"\n\n'
        "[presets.race_balanced]\n"
        f'racers = ["{architect_m}", "{builder_m}"]\n'
        f'judge = "{verifier_m}"\n'
    )


def write_starter_config(
    dest: Path | str = "flock.toml",
    *,
    catalog: dict[str, Any] | None = None,
    overwrite: bool = False,
) -> Path:
    """Write a starter ``flock.toml`` to *dest* without clobbering existing files by default."""
    target = Path(dest).expanduser().resolve()
    if target.exists() and not overwrite:
        raise FileExistsError(f"Config file already exists: {target} (pass overwrite=True to replace)")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(generate_starter_config(catalog), encoding="utf-8")
    return target
