"""Cross-platform locking, atomic BridgeRegistry, fenced LiveTelemetryStore, and RO state.db reader.

NEVER opens Hermes ``state.db`` in read-write mode; all queries use SQLite URI
``?mode=ro`` with ``PRAGMA query_only = ON``. All ``hermes-flock`` metadata is
persisted separately in ``flock_state.json`` and ``flock_live.json``.
"""

from __future__ import annotations

import copy
import ctypes
import hashlib
import json
import os
import random
import sqlite3
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

from .catalog import get_profile_home, list_profiles
from .config import default_hermes_home, default_live_path, default_state_path


class CorruptRegistryError(RuntimeError):
    """Raised when an existing registry JSON file is malformed and preserved as a backup."""


def _file_sig(path: Path) -> tuple[int, int]:
    try:
        st = path.stat()
        return (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return (0, 0)


if sys.platform == "win32":
    _K32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _K32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    _K32.OpenProcess.restype = ctypes.c_void_p
    _K32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    _K32.WaitForSingleObject.restype = ctypes.c_uint32
    _K32.CloseHandle.argtypes = [ctypes.c_void_p]
    _K32.CloseHandle.restype = ctypes.c_int


def is_pid_alive(pid: int | None) -> bool:
    """Return True if *pid* is currently alive across Windows, macOS, and Linux."""
    if not pid or int(pid) <= 0:
        return False
    p = int(pid)
    if sys.platform == "win32":
        process_query_limited = 0x1000
        synchronize = 0x00100000
        h = _K32.OpenProcess(process_query_limited | synchronize, False, p)
        if not h:
            err = ctypes.get_last_error()
            return err == 5  # ERROR_ACCESS_DENIED -> conservatively assume alive
        try:
            res = _K32.WaitForSingleObject(h, 0)
            return res in (0x00000102, 0xFFFFFFFF)  # WAIT_TIMEOUT or WAIT_FAILED
        finally:
            _K32.CloseHandle(h)
    try:
        os.kill(p, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


class InterProcessFileLock:
    """Cross-platform sidecar file lock with bounded timeout and stale-lock recovery."""

    def __init__(
        self,
        lock_path: Path,
        *,
        timeout: float = 5.0,
        stale_after: float = 30.0,
    ) -> None:
        self.lock_path = Path(lock_path)
        self.timeout = float(timeout)
        self.stale_after = float(stale_after)
        self._fd: int | None = None

    def _try_recover_stale_lock(self) -> bool:
        """Remove lock sidecar if its recorded owner PID is provably dead and lock is stale."""
        try:
            if not self.lock_path.exists():
                return False
            st = self.lock_path.stat()
            raw = self.lock_path.read_text(encoding="utf-8", errors="replace").strip()
            owner_pid: int | None = None
            if raw:
                first_tok = raw.split(":", 1)[0].strip()
                if first_tok.isdigit():
                    owner_pid = int(first_tok)
            age = time.time() - float(st.st_mtime)
            if owner_pid is not None and not is_pid_alive(owner_pid):
                self.lock_path.unlink(missing_ok=True)
                return True
            if owner_pid is None and age >= self.stale_after:
                self.lock_path.unlink(missing_ok=True)
                return True
        except OSError:
            return False
        return False

    def __enter__(self) -> InterProcessFileLock:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + self.timeout
        recovered_once = False

        while True:
            fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o600)
            try:
                if os.lseek(fd, 0, os.SEEK_END) == 0:
                    os.write(fd, b"0\n")
                if sys.platform == "win32":
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

                # Record owner PID & timestamp beyond byte 0 (preserving byte-0 lock offset on Win32)
                try:
                    os.lseek(fd, 0, os.SEEK_SET)
                    meta = f"{os.getpid()}:{int(time.time())}\n".encode("ascii")
                    os.write(fd, meta)
                except OSError:
                    pass
                self._fd = fd
                return self
            except OSError:
                os.close(fd)
                if not recovered_once and time.monotonic() >= deadline - min(0.5, self.timeout * 0.25):
                    recovered_once = True
                    if self._try_recover_stale_lock():
                        continue
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out acquiring state lock {self.lock_path}")
                time.sleep(random.uniform(0.01, 0.025))

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        fd = self._fd
        self._fd = None
        if fd is not None:
            try:
                if sys.platform == "win32":
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
            finally:
                os.close(fd)


def atomic_write_json(path: Path, data: dict[str, Any], *, prefix: str = ".flock_") -> None:
    """Atomically persist JSON using a private temp file, fsync, and ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, indent=2, ensure_ascii=False)
    fd, tmp_name = tempfile.mkstemp(prefix=prefix, suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except OSError:
                pass
        for attempt in range(5):
            try:
                os.replace(tmp_name, target)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(random.uniform(0.015, 0.04))
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


# ── Read-Only SQLite state.db Transcript Reader ──────────────────────────────


def _open_ro(db_path: Path) -> sqlite3.Connection:
    if not db_path.exists():
        raise FileNotFoundError(f"Hermes state.db not found at {db_path}")
    uri = db_path.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON")
    return conn


def _truncate_text(value: Any, max_chars: int) -> str:
    if value is None:
        return ""
    text = str(value)
    if max_chars > 0 and len(text) > max_chars:
        return text[:max_chars] + f"\n... [truncated {len(text) - max_chars} chars]"
    return text


def _row_to_session_summary(row: sqlite3.Row, profile: str) -> dict[str, Any]:
    keys = row.keys()
    return {
        "session_id": row["id"],
        "profile": profile,
        "title": row["title"] if "title" in keys else None,
        "model": row["model"] if "model" in keys else None,
        "billing_provider": row["billing_provider"] if "billing_provider" in keys else None,
        "source": row["source"] if "source" in keys else None,
        "created_source": row["created_source"] if "created_source" in keys else None,
        "cwd": row["cwd"] if "cwd" in keys else None,
        "git_branch": row["git_branch"] if "git_branch" in keys else None,
        "message_count": row["message_count"] if "message_count" in keys else 0,
        "tool_call_count": row["tool_call_count"] if "tool_call_count" in keys else 0,
        "input_tokens": row["input_tokens"] if "input_tokens" in keys else 0,
        "output_tokens": row["output_tokens"] if "output_tokens" in keys else 0,
        "cache_read_tokens": row["cache_read_tokens"] if "cache_read_tokens" in keys else 0,
        "reasoning_tokens": row["reasoning_tokens"] if "reasoning_tokens" in keys else 0,
        "estimated_cost_usd": row["estimated_cost_usd"] if "estimated_cost_usd" in keys else None,
        "started_at": row["started_at"] if "started_at" in keys else None,
        "last_activity_at": row["last_activity_at"] if "last_activity_at" in keys else None,
        "ended_at": row["ended_at"] if "ended_at" in keys else None,
        "end_reason": row["end_reason"] if "end_reason" in keys else None,
        "archived": bool(row["archived"]) if "archived" in keys else False,
        "pinned": bool(row["pinned"]) if "pinned" in keys else False,
    }


def query_hermes_sessions(
    profile: str,
    *,
    limit: int = 30,
    source: str | None = None,
    search: str | None = None,
    cwd_filter: str | None = None,
    include_archived: bool = False,
    local_home: Path | None = None,
) -> list[dict[str, Any]]:
    """Query sessions from a Hermes profile's ``state.db`` strictly read-only."""
    home = local_home or default_hermes_home()
    p_home = get_profile_home(profile, local_home=home)
    db_path = p_home / "state.db"
    if not db_path.exists():
        return []

    clauses: list[str] = ["COALESCE(hidden, 0) = 0"]
    params: list[Any] = []
    if not include_archived:
        clauses.append("COALESCE(archived, 0) = 0")
    if source:
        clauses.append("source = ?")
        params.append(source.strip())
    if search:
        like = f"%{search.strip()}%"
        clauses.append("(COALESCE(title, '') LIKE ? OR id LIKE ? OR COALESCE(model, '') LIKE ?)")
        params.extend([like, like, like])
    if cwd_filter:
        clauses.append("COALESCE(cwd, '') LIKE ?")
        params.append(f"%{cwd_filter.strip()}%")

    where_sql = " AND ".join(clauses)
    sql = (
        "SELECT id, title, model, billing_provider, source, created_source, cwd, git_branch, "
        "message_count, tool_call_count, input_tokens, output_tokens, cache_read_tokens, "
        "reasoning_tokens, estimated_cost_usd, started_at, last_activity_at, ended_at, "
        "end_reason, archived, pinned "
        f"FROM sessions WHERE {where_sql} "
        "ORDER BY COALESCE(last_activity_at, started_at) DESC LIMIT ?"
    )
    params.append(max(1, min(int(limit), 500)))

    conn = _open_ro(db_path)
    try:
        rows = conn.execute(sql, params).fetchall()
        return [_row_to_session_summary(r, profile) for r in rows]
    finally:
        conn.close()


def _resolve_session_row(conn: sqlite3.Connection, session_id: str) -> sqlite3.Row:
    exact = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
    if exact is not None:
        return exact
    matches = conn.execute(
        "SELECT * FROM sessions WHERE id LIKE ? ORDER BY started_at DESC LIMIT 2",
        (f"{session_id}%",),
    ).fetchall()
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous session_id prefix {session_id!r}; provide more characters.")
    raise KeyError(f"Session {session_id!r} not found.")


def read_hermes_session(
    profile: str,
    session_id: str,
    *,
    include_messages: bool = True,
    max_messages: int = 50,
    max_chars_per_msg: int = 4000,
    local_home: Path | None = None,
) -> dict[str, Any]:
    """Read a session and its active transcript from Hermes ``state.db`` strictly read-only."""
    home = local_home or default_hermes_home()
    p_home = get_profile_home(profile, local_home=home)
    db_path = p_home / "state.db"
    conn = _open_ro(db_path)
    try:
        row = _resolve_session_row(conn, session_id)
        summary = _row_to_session_summary(row, profile)
        if not include_messages:
            return summary

        total_row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM messages WHERE session_id = ? AND COALESCE(active, 1) = 1",
            (row["id"],),
        ).fetchone()
        total_messages = int(total_row["cnt"]) if total_row else 0

        limit_n = max(1, min(int(max_messages), 500))
        msg_rows = conn.execute(
            "SELECT id, role, content, tool_name, tool_call_id, tool_calls, timestamp, finish_reason "
            "FROM messages WHERE session_id = ? AND COALESCE(active, 1) = 1 "
            "ORDER BY id DESC LIMIT ?",
            (row["id"], limit_n),
        ).fetchall()
        msg_rows = list(reversed(msg_rows))

        messages: list[dict[str, Any]] = []
        for mr in msg_rows:
            item: dict[str, Any] = {
                "id": mr["id"],
                "role": mr["role"],
                "content": _truncate_text(mr["content"], max_chars_per_msg),
                "timestamp": mr["timestamp"],
            }
            if mr["tool_name"]:
                item["tool_name"] = mr["tool_name"]
            if mr["tool_call_id"]:
                item["tool_call_id"] = mr["tool_call_id"]
            if mr["tool_calls"]:
                item["tool_calls"] = _truncate_text(mr["tool_calls"], max_chars_per_msg)
            if mr["finish_reason"]:
                item["finish_reason"] = mr["finish_reason"]
            messages.append(item)

        summary["total_messages"] = total_messages
        summary["returned_messages"] = len(messages)
        summary["truncated"] = total_messages > len(messages)
        summary["messages"] = messages
        return summary
    finally:
        conn.close()


def find_session_across_profiles(
    session_id: str,
    *,
    local_home: Path | None = None,
) -> tuple[str, str] | None:
    """Locate ``(profile, resolved_session_id)`` across all Hermes profiles, if present."""
    home = local_home or default_hermes_home()
    for pinfo in list_profiles(local_home=home):
        pname = pinfo["name"]
        db_path = Path(pinfo["state_db_path"])
        if not db_path.exists():
            continue
        try:
            conn = _open_ro(db_path)
            try:
                row = _resolve_session_row(conn, session_id)
                return pname, str(row["id"])
            except (KeyError, ValueError):
                continue
            finally:
                conn.close()
        except Exception:
            continue
    return None


def get_latest_assistant_reply(
    profile: str,
    session_id: str,
    *,
    min_timestamp: float | None = None,
    local_home: Path | None = None,
) -> str | None:
    """Return the latest non-empty assistant message text from ``state.db``, if available."""
    home = local_home or default_hermes_home()
    p_home = get_profile_home(profile, local_home=home)
    db_path = p_home / "state.db"
    if not db_path.exists():
        return None
    conn = _open_ro(db_path)
    try:
        sql = (
            "SELECT content, timestamp FROM messages "
            "WHERE session_id = ? AND role = 'assistant' AND COALESCE(active, 1) = 1 "
            "AND COALESCE(content, '') != '' "
        )
        params: list[Any] = [session_id]
        if min_timestamp is not None:
            sql += "AND timestamp >= ? "
            params.append(min_timestamp)
        sql += "ORDER BY id DESC LIMIT 1"
        row = conn.execute(sql, params).fetchone()
        return str(row["content"]) if row and row["content"] else None
    finally:
        conn.close()


# ── Transactional Atomic BridgeRegistry ──────────────────────────────────────


class BridgeRegistry:
    """Thread- and process-safe, transactional JSON registry of workers, swarms, and boards."""

    def __init__(self, state_path: Path | None = None) -> None:
        self.path = Path(state_path) if state_path is not None else default_state_path()
        self._lock_path = self.path.with_name(self.path.name + ".lock")
        self._lock = threading.RLock()
        self._last_sig: tuple[int, int] = (0, 0)
        self._data: dict[str, Any] = {"version": 1, "revision": 0, "workers": {}, "swarms": {}}
        self._load_initial()

    def _backup_corrupt_file(self) -> Path | None:
        try:
            if not self.path.exists():
                return None
            existing = list(self.path.parent.glob(f"{self.path.name}.corrupt.*"))
            if existing:
                return existing[0]
            backup = self.path.with_name(f"{self.path.name}.corrupt.{int(time.time())}")
            backup.write_bytes(self.path.read_bytes())
            return backup
        except OSError:
            return None

    def _read_disk_data(self) -> tuple[dict[str, Any], tuple[int, int]]:
        if not self.path.exists():
            return {"version": 1, "revision": 0, "workers": {}, "swarms": {}}, (0, 0)
        raw_text: str | None = None
        for attempt in range(4):
            try:
                raw_text = self.path.read_text(encoding="utf-8", errors="replace")
                break
            except PermissionError:
                if attempt == 3:
                    raise
                time.sleep(random.uniform(0.01, 0.03))
        assert raw_text is not None
        try:
            loaded = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            backup = self._backup_corrupt_file()
            raise CorruptRegistryError(
                f"Corrupt registry JSON at {self.path} (backed up to {backup}): {exc}"
            ) from exc
        if not isinstance(loaded, dict):
            backup = self._backup_corrupt_file()
            raise CorruptRegistryError(
                f"Invalid registry root type in {self.path} (backed up to {backup})"
            )
        normalized = {
            "version": int(loaded.get("version") or 1),
            "revision": int(loaded.get("revision") or 0),
            "workers": dict(loaded.get("workers") or {}),
            "swarms": dict(loaded.get("swarms") or {}),
        }
        return normalized, _file_sig(self.path)

    def _load_initial(self) -> None:
        with self._lock:
            if not self.path.exists():
                self._data = {"version": 1, "revision": 0, "workers": {}, "swarms": {}}
                self._last_sig = (0, 0)
                return
            data, sig = self._read_disk_data()
            self._data = data
            self._last_sig = sig

    def reload_if_changed(self, *, force: bool = False) -> bool:
        sig = _file_sig(self.path)
        if not force and sig == self._last_sig and (sig != (0, 0) or not self.path.exists()):
            return False
        with self._lock, InterProcessFileLock(self._lock_path):
            data, new_sig = self._read_disk_data()
            self._data = data
            self._last_sig = new_sig
            return True

    def _mutate(self, mutator: Callable[[dict[str, Any]], Any]) -> Any:
        with self._lock, InterProcessFileLock(self._lock_path):
            disk_data, _ = self._read_disk_data()
            candidate = copy.deepcopy(disk_data)
            result = mutator(candidate)
            candidate["revision"] = int(candidate.get("revision") or 0) + 1
            atomic_write_json(self.path, candidate, prefix=".flock_state_")
            self._data = candidate
            self._last_sig = _file_sig(self.path)
            return result

    def snapshot(self) -> dict[str, Any]:
        """Return a deep copy of the full registry state."""
        self.reload_if_changed()
        with self._lock:
            return copy.deepcopy(self._data)

    # ── Workers ──────────────────────────────────────────────────────────

    def upsert_worker(self, worker: dict[str, Any]) -> dict[str, Any]:
        wid = str(worker["worker_id"])
        stored = copy.deepcopy(worker)

        def _mut(cand: dict[str, Any]) -> dict[str, Any]:
            cand["workers"][wid] = copy.deepcopy(stored)
            return copy.deepcopy(cand["workers"][wid])

        return self._mutate(_mut)

    def update_worker(self, worker_id: str, **fields: Any) -> dict[str, Any] | None:
        def _mut(cand: dict[str, Any]) -> dict[str, Any] | None:
            existing = cand["workers"].get(worker_id)
            if existing is None:
                return None
            existing.update(copy.deepcopy(fields))
            existing["updated_at"] = time.time()
            return copy.deepcopy(existing)

        return self._mutate(_mut)

    def get_worker(self, worker_id: str) -> dict[str, Any] | None:
        self.reload_if_changed()
        with self._lock:
            w = self._data["workers"].get(worker_id)
            return copy.deepcopy(w) if w else None

    def remove_worker(self, worker_id: str) -> dict[str, Any] | None:
        def _mut(cand: dict[str, Any]) -> dict[str, Any] | None:
            w = cand["workers"].pop(worker_id, None)
            return copy.deepcopy(w) if w is not None else None

        self.reload_if_changed()
        if worker_id not in self._data.get("workers", {}):
            return None
        return self._mutate(_mut)

    def list_workers(
        self,
        *,
        swarm_id: str | None = None,
        include_deleted: bool = False,
    ) -> list[dict[str, Any]]:
        self.reload_if_changed()
        with self._lock:
            out: list[dict[str, Any]] = []
            for w in self._data["workers"].values():
                if not include_deleted and w.get("status") == "deleted":
                    continue
                if swarm_id and w.get("swarm_id") != swarm_id:
                    continue
                out.append(copy.deepcopy(w))
            out.sort(key=lambda item: float(item.get("created_at") or 0), reverse=True)
            return out

    def find_worker(self, target: str) -> dict[str, Any] | None:
        """Resolve a worker by ``worker_id``, ``name``, or ``session_id`` (exact or unique prefix)."""
        t = (target or "").strip()
        if not t:
            return None
        self.reload_if_changed()
        with self._lock:
            if t in self._data["workers"]:
                return copy.deepcopy(self._data["workers"][t])

            by_name = [
                w
                for w in self._data["workers"].values()
                if w.get("name") == t and w.get("status") not in ("deleted", "handed_off")
            ]
            if not by_name:
                by_name = [
                    w
                    for w in self._data["workers"].values()
                    if w.get("name") == t and w.get("status") != "deleted"
                ]
            if by_name:
                by_name.sort(key=lambda x: float(x.get("updated_at") or 0), reverse=True)
                return copy.deepcopy(by_name[0])

            by_sid = [w for w in self._data["workers"].values() if w.get("session_id") == t]
            if by_sid:
                by_sid.sort(key=lambda x: float(x.get("updated_at") or 0), reverse=True)
                return copy.deepcopy(by_sid[0])

            by_prefix = [
                w
                for w in self._data["workers"].values()
                if (w.get("session_id") or "").startswith(t)
            ]
            if len(by_prefix) == 1:
                return copy.deepcopy(by_prefix[0])
            return None

    # ── Swarms & Shared Board ────────────────────────────────────────────

    def create_swarm(self, swarm: dict[str, Any]) -> dict[str, Any]:
        sid = str(swarm["swarm_id"])
        stored = copy.deepcopy(swarm)
        stored.setdefault("board", [])
        stored.setdefault("next_seq", 1)

        def _mut(cand: dict[str, Any]) -> dict[str, Any]:
            cand["swarms"][sid] = copy.deepcopy(stored)
            return copy.deepcopy(cand["swarms"][sid])

        return self._mutate(_mut)

    def update_swarm(self, swarm_id: str, **fields: Any) -> dict[str, Any] | None:
        def _mut(cand: dict[str, Any]) -> dict[str, Any] | None:
            swarm = cand["swarms"].get(swarm_id)
            if swarm is None:
                return None
            swarm.update(copy.deepcopy(fields))
            swarm["updated_at"] = time.time()
            return copy.deepcopy(swarm)

        return self._mutate(_mut)

    def clear_deleted_history(self) -> dict[str, int]:
        """Remove deleted/handed-off workers and non-running orphaned swarms."""

        def _mut(cand: dict[str, Any]) -> dict[str, int]:
            del_wids = [
                wid
                for wid, w in cand["workers"].items()
                if w.get("status") in ("deleted", "handed_off")
            ]
            for wid in del_wids:
                cand["workers"].pop(wid, None)

            active_sids = {
                w.get("swarm_id") for w in cand["workers"].values() if w.get("swarm_id")
            }
            del_swarms = [
                sid
                for sid, s in cand["swarms"].items()
                if sid not in active_sids and s.get("status") != "running"
            ]
            for sid in del_swarms:
                cand["swarms"].pop(sid, None)
            return {"workers_removed": len(del_wids), "swarms_removed": len(del_swarms)}

        return self._mutate(_mut)

    def get_swarm(self, swarm_id: str) -> dict[str, Any] | None:
        self.reload_if_changed()
        with self._lock:
            s = self._data["swarms"].get(swarm_id)
            return copy.deepcopy(s) if s else None

    def list_swarms(self) -> list[dict[str, Any]]:
        self.reload_if_changed()
        with self._lock:
            items = [copy.deepcopy(s) for s in self._data["swarms"].values()]
            items.sort(key=lambda x: float(x.get("created_at") or 0), reverse=True)
            return items

    def post_board(
        self,
        swarm_id: str,
        *,
        sender: str,
        text: str,
        kind: str = "note",
        to: str = "all",
        worker_id: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any] | None:
        def _mut(cand: dict[str, Any]) -> dict[str, Any] | None:
            swarm = cand["swarms"].get(swarm_id)
            if swarm is None:
                return None
            seq = int(swarm.get("next_seq") or 1)
            swarm["next_seq"] = seq + 1
            entry = {
                "seq": seq,
                "ts": time.time(),
                "sender": sender,
                "to": to,
                "kind": kind,
                "text": text,
                "worker_id": worker_id,
                "session_id": session_id,
            }
            swarm.setdefault("board", []).append(entry)
            return copy.deepcopy(entry)

        return self._mutate(_mut)

    def read_board(self, swarm_id: str, *, since_seq: int = 0) -> list[dict[str, Any]]:
        self.reload_if_changed()
        with self._lock:
            swarm = self._data["swarms"].get(swarm_id)
            if swarm is None:
                return []
            return [
                copy.deepcopy(item)
                for item in (swarm.get("board") or [])
                if int(item.get("seq") or 0) > int(since_seq)
            ]

    # ── Startup / Cross-Process Reconciliation ────────────────────────────

    def reconcile_stale_runs(self, *, local_home: Path | None = None) -> int:
        """Recover stale ``starting``/``running`` workers whose owner PID has exited."""
        self.reload_if_changed(force=True)
        with self._lock:
            candidates = [
                copy.deepcopy(w)
                for w in self._data["workers"].values()
                if w.get("status") in ("starting", "running")
            ]

        if not candidates:
            return 0

        recoveries: dict[str, dict[str, Any]] = {}
        for w in candidates:
            wid = w["worker_id"]
            if is_pid_alive(w.get("bridge_pid")) or is_pid_alive(w.get("pid")):
                continue
            profile = w.get("profile") or "default"
            sid = w.get("session_id")
            recovered_text: str | None = None
            if sid and not str(sid).startswith("mock-"):
                try:
                    recovered_text = get_latest_assistant_reply(
                        profile,
                        sid,
                        min_timestamp=w.get("turn_started_at"),
                        local_home=local_home,
                    )
                except Exception:
                    recovered_text = None
            recoveries[wid] = {
                "expected_run_id": w.get("run_id"),
                "expected_turn_started_at": w.get("turn_started_at"),
                "recovered_text": recovered_text,
            }

        if not recoveries:
            return 0

        def _apply(cand: dict[str, Any]) -> int:
            changed = 0
            now = time.time()
            for wid, rec in recoveries.items():
                cur = cand["workers"].get(wid)
                if not cur or cur.get("status") not in ("starting", "running"):
                    continue
                if cur.get("run_id") != rec["expected_run_id"]:
                    continue
                if cur.get("turn_started_at") != rec["expected_turn_started_at"]:
                    continue
                if is_pid_alive(cur.get("bridge_pid")) or is_pid_alive(cur.get("pid")):
                    continue
                if rec["recovered_text"]:
                    cur["status"] = "idle"
                    cur["last_response"] = rec["recovered_text"]
                    cur["last_error"] = "Recovered reply from Hermes state.db after supervisor exit."
                else:
                    cur["status"] = "interrupted_or_recovered"
                    cur["last_error"] = (
                        "Runner process exited while turn was in flight; "
                        "inspect session transcript before retrying or deleting."
                    )
                cur["pid"] = None
                cur["bridge_pid"] = None
                cur["current_activity"] = cur["status"]
                cur["finished_at"] = now
                cur["updated_at"] = now
                changed += 1
            return changed

        return self._mutate(_apply)


# ── Fenced LiveTelemetryStore (flock_live.json) ──────────────────────────────


class LiveTelemetryStore:
    """Inter-process safe, fenced live telemetry snapshot store (``flock_live.json``).

    Stores both active streaming worker updates and complete orchestration run
    records (runs, ``#seq`` board messages, worker states, diffs, timings, and
    verdicts) for real-time consumption by the local Web UI and Antigravity sidecar.
    """

    MAX_RUNS = 30
    MAX_WORKERS = 120
    MAX_BOARD_MESSAGES = 250

    def __init__(
        self,
        *,
        live_path: Path | None = None,
        state_path: Path | None = None,
        throttle_seconds: float = 0.25,
    ) -> None:
        self.path = Path(live_path) if live_path is not None else default_live_path(state_path)
        self._lock_path = self.path.with_name(self.path.name + ".lock")
        self.throttle_seconds = float(throttle_seconds)
        self._lock = threading.RLock()
        self._last_flush: dict[str, float] = {}

    @staticmethod
    def _empty_doc() -> dict[str, Any]:
        return {
            "version": 1,
            "revision": 0,
            "updated_at": 0.0,
            "active_run_id": None,
            "runs": {},
            "workers": {},
        }

    def _read_raw_doc(self) -> dict[str, Any]:
        if not self.path.exists():
            return self._empty_doc()
        try:
            loaded = json.loads(self.path.read_text(encoding="utf-8", errors="replace"))
            if not isinstance(loaded, dict):
                return self._empty_doc()
            doc = self._empty_doc()
            doc["version"] = int(loaded.get("version") or 1)
            doc["revision"] = int(loaded.get("revision") or 0)
            doc["updated_at"] = float(loaded.get("updated_at") or 0.0)
            doc["active_run_id"] = loaded.get("active_run_id")
            if isinstance(loaded.get("runs"), dict):
                doc["runs"] = dict(loaded["runs"])
            if isinstance(loaded.get("workers"), dict):
                doc["workers"] = dict(loaded["workers"])
            return doc
        except Exception:
            return self._empty_doc()

    @classmethod
    def _prune_doc(cls, doc: dict[str, Any]) -> None:
        # Mark running worker entries with dead bridge_pid as stale (never drop completed snapshots)
        workers = doc.get("workers") or {}
        cleaned_workers: dict[str, dict[str, Any]] = {}
        for wid, item in workers.items():
            if not isinstance(item, dict):
                continue
            st = str(item.get("status") or "")
            bp = item.get("bridge_pid")
            if st in ("starting", "running") and bp is not None and not is_pid_alive(bp):
                item = dict(item)
                item["status"] = "interrupted_or_recovered"
                item["current_activity"] = "interrupted_or_recovered"
            cleaned_workers[str(wid)] = item

        if len(cleaned_workers) > cls.MAX_WORKERS:
            ordered_w = sorted(
                cleaned_workers.items(),
                key=lambda kv: float(kv[1].get("updated_at") or 0.0),
                reverse=True,
            )[: cls.MAX_WORKERS]
            cleaned_workers = dict(ordered_w)
        doc["workers"] = cleaned_workers

        runs = doc.get("runs") or {}
        if len(runs) > cls.MAX_RUNS:
            ordered_r = sorted(
                runs.items(),
                key=lambda kv: float(kv[1].get("updated_at") or kv[1].get("created_at") or 0.0),
                reverse=True,
            )[: cls.MAX_RUNS]
            doc["runs"] = dict(ordered_r)

    def _mutate_doc(self, mutator: Callable[[dict[str, Any]], Any]) -> Any:
        with self._lock, InterProcessFileLock(self._lock_path):
            doc = self._read_raw_doc()
            self._prune_doc(doc)
            result = mutator(doc)
            doc["revision"] = int(doc.get("revision") or 0) + 1
            doc["updated_at"] = time.time()
            self._prune_doc(doc)
            atomic_write_json(self.path, doc, prefix=".flock_live_")
            return result

    @staticmethod
    def compute_etag(snapshot: dict[str, Any]) -> str:
        """Compute a deterministic quoted HTTP ETag for *snapshot*."""
        payload = json.dumps(snapshot, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
        return f'"{digest}"'

    def read_snapshot(self) -> dict[str, Any]:
        """Return the full normalized ``flock_live.json`` document for Web UI / sidecar."""
        doc = self._read_raw_doc()
        self._prune_doc(doc)
        return doc

    def read_snapshot_with_etag(self) -> tuple[dict[str, Any], str]:
        """Return ``(snapshot_dict, quoted_etag)`` for HTTP 304 conditional responses."""
        snap = self.read_snapshot()
        return snap, self.compute_etag(snap)

    def read_all(self) -> dict[str, dict[str, Any]]:
        """Return the active/recent workers map (for runner view merging)."""
        snap = self.read_snapshot()
        return dict(snap.get("workers") or {})

    # ── Orchestration Run Telemetry ──────────────────────────────────────

    def upsert_run(self, run_id: str, data: dict[str, Any]) -> dict[str, Any]:
        """Create or merge an orchestration run record and set it as ``active_run_id``."""
        rid = str(run_id)
        now = time.time()

        def _mut(doc: dict[str, Any]) -> dict[str, Any]:
            existing = dict(doc["runs"].get(rid) or {})
            merged = {
                "run_id": rid,
                "swarm_id": existing.get("swarm_id") or rid,
                "mode": existing.get("mode") or "flock",
                "title": existing.get("title") or rid,
                "preset": existing.get("preset"),
                "goal": existing.get("goal") or "",
                "status": existing.get("status") or "running",
                "backend": existing.get("backend") or "hermes",
                "created_at": existing.get("created_at") or now,
                "updated_at": now,
                "finished_at": existing.get("finished_at"),
                "elapsed_s": existing.get("elapsed_s"),
                "roster": existing.get("roster") or [],
                "board": existing.get("board") or [],
                "diffs": existing.get("diffs") or {},
                "verdict": existing.get("verdict"),
                "timings": existing.get("timings") or {"total_ms": 0, "phases": {}},
                "summary": existing.get("summary"),
            }
            merged.update(copy.deepcopy(data))
            merged["run_id"] = rid
            merged["updated_at"] = now
            doc["runs"][rid] = merged
            doc["active_run_id"] = rid
            return copy.deepcopy(merged)

        return self._mutate_doc(_mut)

    def update_run(self, run_id: str, **fields: Any) -> dict[str, Any] | None:
        """Update specific fields on an existing orchestration run record."""
        rid = str(run_id)
        now = time.time()

        def _mut(doc: dict[str, Any]) -> dict[str, Any] | None:
            run = doc["runs"].get(rid)
            if run is None:
                return None
            run.update(copy.deepcopy(fields))
            run["updated_at"] = now
            if run.get("finished_at") and run.get("created_at") and run.get("elapsed_s") is None:
                run["elapsed_s"] = round(max(0.0, float(run["finished_at"]) - float(run["created_at"])), 3)
            return copy.deepcopy(run)

        return self._mutate_doc(_mut)

    def append_board_message(self, run_id: str, message: dict[str, Any]) -> dict[str, Any]:
        """Append a ``#seq`` message to a run's live board feed (auto-assigning ``seq`` if absent)."""
        rid = str(run_id)
        now = time.time()

        def _mut(doc: dict[str, Any]) -> dict[str, Any]:
            run = doc["runs"].setdefault(
                rid,
                {
                    "run_id": rid,
                    "swarm_id": rid,
                    "mode": "flock",
                    "title": rid,
                    "status": "running",
                    "backend": "hermes",
                    "created_at": now,
                    "updated_at": now,
                    "board": [],
                    "diffs": {},
                    "timings": {"total_ms": 0, "phases": {}},
                },
            )
            board: list[dict[str, Any]] = run.setdefault("board", [])
            entry = copy.deepcopy(message)
            if "seq" not in entry or entry["seq"] is None:
                last_seq = max((int(m.get("seq") or 0) for m in board), default=0)
                entry["seq"] = last_seq + 1
            entry.setdefault("ts", now)
            entry.setdefault("sender", "coordinator")
            entry.setdefault("to", "all")
            entry.setdefault("kind", "note")
            entry.setdefault("text", "")
            # Deduplicate by seq if already synced from BridgeRegistry
            if not any(int(m.get("seq") or 0) == int(entry["seq"]) for m in board):
                board.append(entry)
            if len(board) > self.MAX_BOARD_MESSAGES:
                del board[: len(board) - self.MAX_BOARD_MESSAGES]
            run["updated_at"] = now
            return copy.deepcopy(entry)

        return self._mutate_doc(_mut)

    def record_diff(self, run_id: str, key: str, diff_info: dict[str, Any]) -> dict[str, Any]:
        """Attach a worktree diff and optional verification result to a run."""
        rid = str(run_id)
        now = time.time()

        def _mut(doc: dict[str, Any]) -> dict[str, Any]:
            run = doc["runs"].setdefault(
                rid,
                {
                    "run_id": rid,
                    "swarm_id": rid,
                    "mode": "race",
                    "title": rid,
                    "status": "running",
                    "created_at": now,
                    "updated_at": now,
                    "board": [],
                    "diffs": {},
                    "timings": {"total_ms": 0, "phases": {}},
                },
            )
            diffs = run.setdefault("diffs", {})
            stored = copy.deepcopy(diff_info)
            diffs[str(key)] = stored
            run["updated_at"] = now
            return copy.deepcopy(stored)

        return self._mutate_doc(_mut)

    def record_verdict(self, run_id: str, verdict_info: dict[str, Any]) -> dict[str, Any]:
        """Attach a judge/verifier verdict to a run."""
        rid = str(run_id)
        now = time.time()

        def _mut(doc: dict[str, Any]) -> dict[str, Any]:
            run = doc["runs"].setdefault(
                rid,
                {
                    "run_id": rid,
                    "swarm_id": rid,
                    "mode": "council",
                    "title": rid,
                    "status": "running",
                    "created_at": now,
                    "updated_at": now,
                    "board": [],
                    "diffs": {},
                    "timings": {"total_ms": 0, "phases": {}},
                },
            )
            stored = copy.deepcopy(verdict_info)
            run["verdict"] = stored
            run["updated_at"] = now
            return copy.deepcopy(stored)

        return self._mutate_doc(_mut)

    def record_timing(self, run_id: str, phase: str, duration_ms: int) -> dict[str, Any]:
        """Record a phase timing metric (milliseconds) on a run."""
        rid = str(run_id)
        now = time.time()

        def _mut(doc: dict[str, Any]) -> dict[str, Any]:
            run = doc["runs"].setdefault(
                rid,
                {
                    "run_id": rid,
                    "swarm_id": rid,
                    "mode": "flock",
                    "title": rid,
                    "status": "running",
                    "created_at": now,
                    "updated_at": now,
                    "board": [],
                    "diffs": {},
                    "timings": {"total_ms": 0, "phases": {}},
                },
            )
            timings = run.setdefault("timings", {"total_ms": 0, "phases": {}})
            phases = timings.setdefault("phases", {})
            phases[str(phase)] = int(duration_ms)
            if phase == "total_ms":
                timings["total_ms"] = int(duration_ms)
            else:
                timings["total_ms"] = sum(int(v) for v in phases.values())
            run["updated_at"] = now
            return copy.deepcopy(timings)

        return self._mutate_doc(_mut)

    # ── Fenced Worker Telemetry ──────────────────────────────────────────

    def publish(
        self,
        worker_id: str,
        payload: dict[str, Any],
        *,
        force: bool = False,
    ) -> bool:
        """Publish a fenced, throttled worker snapshot to ``flock_live.json``."""
        now_mono = time.monotonic()
        with self._lock:
            last = self._last_flush.get(worker_id, 0.0)
            if not force and (now_mono - last) < self.throttle_seconds:
                return False
            try:
                def _mut(doc: dict[str, Any]) -> bool:
                    workers = doc["workers"]
                    existing = workers.get(worker_id)
                    in_turn_run = payload.get("turn_run_id") or payload.get("run_id")
                    in_started = payload.get("turn_started_at")
                    if isinstance(existing, dict):
                        ex_turn_run = existing.get("turn_run_id") or existing.get("run_id")
                        if (
                            ex_turn_run
                            and in_turn_run
                            and ex_turn_run != in_turn_run
                            and existing.get("turn_started_at")
                            and in_started
                            and float(in_started) < float(existing["turn_started_at"])
                        ):
                            return False

                    live_text = str(payload.get("live_text") or "")
                    if len(live_text) > 8000:
                        live_text = live_text[-8000:]
                    last_response = str(payload.get("last_response") or "")
                    if len(last_response) > 12000:
                        last_response = last_response[:12000] + "\n... [truncated]"
                    events = list(payload.get("recent_events") or [])[-30:]

                    merged = dict(existing) if isinstance(existing, dict) else {}
                    merged.update(
                        {
                            "worker_id": worker_id,
                            "run_id": payload.get("orchestration_run_id")
                            or payload.get("swarm_id")
                            or merged.get("run_id")
                            or in_turn_run,
                            "turn_run_id": in_turn_run or merged.get("turn_run_id"),
                            "swarm_id": payload.get("swarm_id", merged.get("swarm_id")),
                            "bridge_pid": payload.get("bridge_pid"),
                            "name": payload.get("name") or merged.get("name") or worker_id,
                            "role": payload.get("role", merged.get("role")),
                            "model": payload.get("model") or merged.get("model") or "",
                            "resolved_model": payload.get("resolved_model") or merged.get("resolved_model"),
                            "family": payload.get("family") or merged.get("family") or "other",
                            "family_label": payload.get("family_label") or merged.get("family_label") or "Other",
                            "profile": payload.get("profile") or merged.get("profile") or "default",
                            "status": payload.get("status") or merged.get("status") or "running",
                            "current_activity": payload.get("current_activity") or "running",
                            "live_text": live_text,
                            "last_response": last_response or merged.get("last_response") or "",
                            "last_error": payload.get("last_error", merged.get("last_error")),
                            "recent_events": events,
                            "session_id": payload.get("session_id") or merged.get("session_id"),
                            "worktree_path": payload.get("worktree_path", merged.get("worktree_path")),
                            "worktree_branch": payload.get("worktree_branch", merged.get("worktree_branch")),
                            "tokens": payload.get("tokens") if payload.get("tokens") is not None else merged.get("tokens", {}),
                            "duration_ms": payload.get("duration_ms", merged.get("duration_ms")),
                            "turn_count": payload.get("turn_count", merged.get("turn_count", 0)),
                            "turn_started_at": in_started or merged.get("turn_started_at"),
                            "finished_at": payload.get("finished_at", merged.get("finished_at")),
                            "updated_at": time.time(),
                        }
                    )
                    workers[worker_id] = merged
                    return True

                written = self._mutate_doc(_mut)
                if written:
                    self._last_flush[worker_id] = now_mono
                return bool(written)
            except (OSError, ValueError, TimeoutError):
                return False

    def clear(self, worker_id: str, *, run_id: str | None = None, keep_snapshot: bool = False) -> None:
        """Clear transient streaming state (or delete entry if ``keep_snapshot=False``)."""
        with self._lock:
            self._last_flush.pop(worker_id, None)
            if not self.path.exists():
                return
            try:
                def _mut(doc: dict[str, Any]) -> None:
                    workers = doc["workers"]
                    existing = workers.get(worker_id)
                    if not isinstance(existing, dict):
                        workers.pop(worker_id, None)
                        return
                    ex_run = existing.get("turn_run_id") or existing.get("run_id")
                    if run_id and ex_run and ex_run != run_id:
                        return
                    if keep_snapshot:
                        existing["live_text"] = ""
                        existing["bridge_pid"] = None
                        existing["updated_at"] = time.time()
                    else:
                        workers.pop(worker_id, None)

                self._mutate_doc(_mut)
            except (OSError, ValueError, TimeoutError):
                pass
