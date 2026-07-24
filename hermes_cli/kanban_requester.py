"""Private requester authority for dispatcher-spawned Kanban workers.

The dispatcher sends a high-entropy, one-use bootstrap token over the child
process's anonymous stdin pipe. Only the token hash is persisted. Redeeming the
token mints a process-local requester identity bound to one board, task, run,
profile, claim lock, PID, and process start time. Worker-facing run transitions
must validate that identity against live database state on every call.

Environment variables remain routing hints for legacy/manual contexts; they are
never accepted as requester authentication by this module.

Trust boundary: the dispatcher owns token minting and the write end of the
anonymous pipe; the launched worker owns the read end. The board stores only a
token hash plus the exact live-run/process binding. A sibling process that can
read public task/run rows or copy ``HERMES_KANBAN_*`` values cannot redeem or
use the capability. An attacker with same-user debugger/memory/file-descriptor
access to either trusted process is outside this in-process capability boundary.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

BOOTSTRAP_ENV = "HERMES_KANBAN_REQUESTER_BOOTSTRAP"
BOOTSTRAP_STDIN_V1 = "stdin-v1"
_BOOTSTRAP_TTL_SECONDS = 30
_MAX_BOOTSTRAP_FRAME_BYTES = 16 * 1024


class RequesterCapabilityError(RuntimeError):
    """A requester bootstrap or live run binding failed closed."""


@dataclass(frozen=True)
class RequesterBootstrap:
    """Dispatcher-owned launch material; the raw token is never persisted."""

    token: str
    task_id: str
    run_id: int
    profile: str
    claim_lock: str
    db_path: str
    board: str
    bootstrap_expires_at: int

    def frame(self, *, worker_pid: int, worker_start_time: int) -> bytes:
        payload = {
            "version": 1,
            "token": self.token,
            "task_id": self.task_id,
            "run_id": self.run_id,
            "profile": self.profile,
            "claim_lock": self.claim_lock,
            "db_path": self.db_path,
            "board": self.board,
            "bootstrap_expires_at": self.bootstrap_expires_at,
            "worker_pid": int(worker_pid),
            "worker_start_time": int(worker_start_time),
        }
        encoded = json.dumps(
            payload, ensure_ascii=True, separators=(",", ":"), sort_keys=True
        ).encode("utf-8")
        if len(encoded) > _MAX_BOOTSTRAP_FRAME_BYTES:
            raise RequesterCapabilityError("requester bootstrap frame is too large")
        return encoded + b"\n"


@dataclass(frozen=True)
class RequesterIdentity:
    """Read-only view of the privately minted process-local requester."""

    task_id: str
    run_id: int
    profile: str
    claim_lock: str
    db_path: str
    board: str
    worker_pid: int
    worker_start_time: int


_current_requester: Optional[RequesterIdentity] = None


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("ascii", errors="strict")).hexdigest()


def _process_start_time(pid: int) -> Optional[int]:
    """Return the repository's cross-platform PID-reuse fingerprint."""
    stat_path = Path(f"/proc/{int(pid)}/stat")
    try:
        return int(stat_path.read_text(encoding="utf-8").split()[21])
    except (FileNotFoundError, IndexError, PermissionError, ValueError, OSError):
        pass
    try:
        import psutil

        return int(round(psutil.Process(int(pid)).create_time() * 100))
    except Exception:
        return None


def _current_process_identity() -> tuple[int, Optional[int]]:
    pid = os.getpid()
    return pid, _process_start_time(pid)


def _connection_db_path(conn: sqlite3.Connection) -> str:
    row = conn.execute("PRAGMA database_list").fetchone()
    if row is None:
        raise RequesterCapabilityError("could not resolve Kanban database identity")
    raw = row[2]
    if not raw:
        raise RequesterCapabilityError(
            "requester capability requires a file-backed board"
        )
    return str(Path(str(raw)).expanduser().resolve())


def _requester_row(conn: sqlite3.Connection, run_id: int):
    return conn.execute(
        "SELECT * FROM run_requester_capabilities WHERE run_id = ?",
        (int(run_id),),
    ).fetchone()


def _prepare_requester_bootstrap(
    conn: sqlite3.Connection,
    task: Any,
    *,
    db_path: Path,
    board: str,
    now: Optional[int] = None,
) -> RequesterBootstrap:
    """Persist a token hash for one exact active run and return launch material."""
    now = int(time.time()) if now is None else int(now)
    run_id = getattr(task, "current_run_id", None)
    profile = (getattr(task, "assignee", None) or "").strip()
    claim_lock = (getattr(task, "claim_lock", None) or "").strip()
    claim_expires = getattr(task, "claim_expires", None)
    task_id = str(getattr(task, "id", "") or "").strip()
    if not task_id or run_id is None or not profile or not claim_lock:
        raise RequesterCapabilityError(
            "requester bootstrap requires an active claimed task/run/profile binding"
        )
    if claim_expires is None or int(claim_expires) <= now:
        raise RequesterCapabilityError(
            "requester bootstrap cannot mint for an expired claim"
        )

    resolved_db = str(Path(db_path).expanduser().resolve())
    live_db = _connection_db_path(conn)
    if resolved_db != live_db:
        raise RequesterCapabilityError("requester bootstrap database binding mismatch")
    board_slug = str(board or "default").strip() or "default"

    live = conn.execute(
        """
        SELECT t.status AS task_status, t.current_run_id, t.assignee,
               t.claim_lock AS task_claim_lock, t.claim_expires AS task_claim_expires,
               r.status AS run_status, r.ended_at, r.profile,
               r.claim_lock AS run_claim_lock, r.claim_expires AS run_claim_expires
          FROM tasks t
          JOIN task_runs r ON r.id = t.current_run_id
         WHERE t.id = ? AND r.id = ?
        """,
        (task_id, int(run_id)),
    ).fetchone()
    if (
        live is None
        or live["task_status"] != "running"
        or int(live["current_run_id"]) != int(run_id)
        or live["run_status"] != "running"
        or live["ended_at"] is not None
        or live["assignee"] != profile
        or live["profile"] != profile
        or live["task_claim_lock"] != claim_lock
        or live["run_claim_lock"] != claim_lock
        or int(live["task_claim_expires"] or 0) <= now
        or int(live["run_claim_expires"] or 0) <= now
    ):
        raise RequesterCapabilityError("requester bootstrap live run binding mismatch")

    token = (
        base64.urlsafe_b64encode(secrets.token_bytes(32)).rstrip(b"=").decode("ascii")
    )
    bootstrap_expires_at = min(int(claim_expires), now + _BOOTSTRAP_TTL_SECONDS)
    try:
        conn.execute(
            """
            INSERT INTO run_requester_capabilities (
                run_id, task_id, profile, claim_lock, token_hash,
                db_path, board, bootstrap_expires_at, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(run_id),
                task_id,
                profile,
                claim_lock,
                _token_hash(token),
                resolved_db,
                board_slug,
                bootstrap_expires_at,
                now,
            ),
        )
    except sqlite3.IntegrityError as exc:
        raise RequesterCapabilityError(
            "requester bootstrap already exists for this run"
        ) from exc

    return RequesterBootstrap(
        token=token,
        task_id=task_id,
        run_id=int(run_id),
        profile=profile,
        claim_lock=claim_lock,
        db_path=resolved_db,
        board=board_slug,
        bootstrap_expires_at=bootstrap_expires_at,
    )


def _activate_requester_bootstrap(
    conn: sqlite3.Connection,
    bootstrap: RequesterBootstrap,
    *,
    worker_pid: int,
    worker_start_time: int,
) -> None:
    """Bind prepared launch material to the exact spawned process identity."""
    if _connection_db_path(conn) != bootstrap.db_path:
        raise RequesterCapabilityError("requester activation database binding mismatch")
    cur = conn.execute(
        """
        UPDATE run_requester_capabilities
           SET worker_pid = ?, worker_start_time = ?
         WHERE run_id = ? AND task_id = ? AND profile = ? AND claim_lock = ?
           AND token_hash = ? AND consumed_at IS NULL
           AND worker_pid IS NULL AND worker_start_time IS NULL
           AND EXISTS (
               SELECT 1 FROM tasks t JOIN task_runs r ON r.id = t.current_run_id
                WHERE t.id = run_requester_capabilities.task_id
                  AND t.current_run_id = run_requester_capabilities.run_id
                  AND t.status = 'running' AND r.status = 'running'
                  AND t.worker_pid = ? AND r.worker_pid = ?
           )
        """,
        (
            int(worker_pid),
            int(worker_start_time),
            bootstrap.run_id,
            bootstrap.task_id,
            bootstrap.profile,
            bootstrap.claim_lock,
            _token_hash(bootstrap.token),
            int(worker_pid),
            int(worker_pid),
        ),
    )
    if cur.rowcount != 1:
        raise RequesterCapabilityError("requester activation binding mismatch")


def _parse_frame(frame: bytes) -> dict[str, Any]:
    if not frame or len(frame) > _MAX_BOOTSTRAP_FRAME_BYTES:
        raise RequesterCapabilityError(
            "requester bootstrap frame is missing or oversized"
        )
    try:
        payload = json.loads(frame.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RequesterCapabilityError("requester bootstrap frame is invalid") from exc
    if not isinstance(payload, dict) or payload.get("version") != 1:
        raise RequesterCapabilityError("requester bootstrap version is invalid")
    required_strings = ("token", "task_id", "profile", "claim_lock", "db_path", "board")
    if any(
        not isinstance(payload.get(key), str) or not payload[key]
        for key in required_strings
    ):
        raise RequesterCapabilityError("requester bootstrap binding is invalid")
    for key in ("run_id", "bootstrap_expires_at", "worker_pid", "worker_start_time"):
        if isinstance(payload.get(key), bool) or not isinstance(payload.get(key), int):
            raise RequesterCapabilityError("requester bootstrap binding is invalid")
    return payload


def _consume_requester_bootstrap_frame(
    frame: bytes,
    *,
    now: Optional[int] = None,
) -> RequesterIdentity:
    """Atomically redeem one scheduler-minted bootstrap frame."""
    global _current_requester
    if _current_requester is not None:
        raise RequesterCapabilityError(
            "requester bootstrap was already consumed in this process"
        )
    payload = _parse_frame(frame)
    now = int(time.time()) if now is None else int(now)
    pid, process_start = _current_process_identity()
    if process_start is None:
        raise RequesterCapabilityError("requester process continuity is unavailable")
    if payload["worker_pid"] != pid or payload["worker_start_time"] != int(
        process_start
    ):
        raise RequesterCapabilityError("requester process continuity binding mismatch")
    if int(payload["bootstrap_expires_at"]) <= now:
        raise RequesterCapabilityError("requester bootstrap expired")

    db_path = str(Path(payload["db_path"]).expanduser().resolve())
    if db_path != payload["db_path"] or not Path(db_path).is_file():
        raise RequesterCapabilityError(
            "requester bootstrap database binding is invalid"
        )

    from hermes_cli import kanban_db as kb

    conn = kb.connect(db_path=Path(db_path))
    try:
        conn.execute("BEGIN IMMEDIATE")
        try:
            row = conn.execute(
                """
                SELECT c.*, t.status AS task_status, t.current_run_id,
                       t.assignee, t.claim_lock AS task_claim_lock,
                       t.claim_expires AS task_claim_expires,
                       t.worker_pid AS task_worker_pid,
                       r.status AS run_status, r.ended_at, r.profile AS run_profile,
                       r.claim_lock AS run_claim_lock,
                       r.claim_expires AS run_claim_expires,
                       r.worker_pid AS run_worker_pid
                  FROM run_requester_capabilities c
                  JOIN tasks t ON t.id = c.task_id
                  JOIN task_runs r ON r.id = c.run_id
                 WHERE c.run_id = ?
                """,
                (int(payload["run_id"]),),
            ).fetchone()
            if row is None:
                raise RequesterCapabilityError(
                    "requester bootstrap has no active scheduler binding"
                )
            if row["consumed_at"] is not None:
                raise RequesterCapabilityError(
                    "requester bootstrap was already consumed"
                )
            stored_hash = str(row["token_hash"] or "")
            supplied_hash = _token_hash(payload["token"])
            if not stored_hash or not hmac.compare_digest(stored_hash, supplied_hash):
                raise RequesterCapabilityError(
                    "requester bootstrap token binding mismatch"
                )
            exact_pairs = (
                (row["task_id"], payload["task_id"]),
                (int(row["run_id"]), int(payload["run_id"])),
                (row["profile"], payload["profile"]),
                (row["claim_lock"], payload["claim_lock"]),
                (row["db_path"], db_path),
                (row["board"], payload["board"]),
                (
                    int(row["bootstrap_expires_at"]),
                    int(payload["bootstrap_expires_at"]),
                ),
                (row["worker_pid"], pid),
                (row["worker_start_time"], int(process_start)),
            )
            if any(left != right for left, right in exact_pairs):
                raise RequesterCapabilityError("requester bootstrap binding mismatch")
            if int(row["bootstrap_expires_at"]) <= now:
                raise RequesterCapabilityError("requester bootstrap expired")
            if (
                row["task_status"] != "running"
                or int(row["current_run_id"] or 0) != int(payload["run_id"])
                or row["assignee"] != payload["profile"]
                or row["task_claim_lock"] != payload["claim_lock"]
                or int(row["task_claim_expires"] or 0) <= now
                or int(row["task_worker_pid"] or 0) != pid
                or row["run_status"] != "running"
                or row["ended_at"] is not None
                or row["run_profile"] != payload["profile"]
                or row["run_claim_lock"] != payload["claim_lock"]
                or int(row["run_claim_expires"] or 0) <= now
                or int(row["run_worker_pid"] or 0) != pid
            ):
                raise RequesterCapabilityError(
                    "requester bootstrap live run binding mismatch"
                )
            cur = conn.execute(
                """
                UPDATE run_requester_capabilities
                   SET consumed_at = ?
                 WHERE run_id = ? AND consumed_at IS NULL AND token_hash = ?
                """,
                (now, int(payload["run_id"]), stored_hash),
            )
            if cur.rowcount != 1:
                raise RequesterCapabilityError(
                    "requester bootstrap was already consumed"
                )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    finally:
        conn.close()

    identity = RequesterIdentity(
        task_id=payload["task_id"],
        run_id=int(payload["run_id"]),
        profile=payload["profile"],
        claim_lock=payload["claim_lock"],
        db_path=db_path,
        board=payload["board"],
        worker_pid=pid,
        worker_start_time=int(process_start),
    )
    _current_requester = identity
    return identity


def consume_requester_bootstrap_from_stdin() -> RequesterIdentity:
    """Consume the dispatcher's bounded one-line frame from anonymous stdin."""
    # The marker is launch-scoped, not ambient authority. Drop it before any
    # later tool-spawned Hermes subprocess can inherit it and mistakenly try to
    # consume that subprocess's unrelated stdin as a requester bootstrap.
    os.environ.pop(BOOTSTRAP_ENV, None)
    frame = sys.stdin.buffer.readline(_MAX_BOOTSTRAP_FRAME_BYTES + 1)
    if len(frame) > _MAX_BOOTSTRAP_FRAME_BYTES:
        raise RequesterCapabilityError("requester bootstrap frame is oversized")
    return _consume_requester_bootstrap_frame(frame)


def current_requester_binding() -> Optional[RequesterIdentity]:
    """Return the active binding after checking PID/start-time continuity."""
    identity = _current_requester
    if identity is None:
        return None
    pid, process_start = _current_process_identity()
    if pid != identity.worker_pid or process_start != identity.worker_start_time:
        raise RequesterCapabilityError("requester process continuity check failed")
    return identity


def run_requires_requester(conn: sqlite3.Connection, task_id: str) -> bool:
    row = conn.execute(
        """
        SELECT 1
          FROM tasks t
          JOIN task_runs r ON r.id = t.current_run_id
         WHERE t.id = ?
           AND (
               r.requester_required = 1
               OR EXISTS (
                   SELECT 1 FROM run_requester_capabilities c
                    WHERE c.run_id = t.current_run_id
               )
           )
        """,
        (str(task_id),),
    ).fetchone()
    return row is not None


def require_requester_for_run(
    conn: sqlite3.Connection,
    task_id: str,
    *,
    requested_board: Optional[str] = None,
    now: Optional[int] = None,
) -> RequesterIdentity:
    """Validate the current process capability against the exact live run."""
    identity = current_requester_binding()
    if identity is None:
        raise RequesterCapabilityError(
            "this run requires an authenticated requester capability"
        )
    if str(task_id) != identity.task_id:
        raise RequesterCapabilityError("requester task binding mismatch")
    if requested_board is not None and str(requested_board) != identity.board:
        raise RequesterCapabilityError("requester board binding mismatch")
    if _connection_db_path(conn) != identity.db_path:
        raise RequesterCapabilityError("requester database isolation mismatch")
    now = int(time.time()) if now is None else int(now)
    row = conn.execute(
        """
        SELECT c.consumed_at, c.worker_pid, c.worker_start_time,
               c.profile AS capability_profile,
               c.claim_lock AS capability_claim_lock,
               c.db_path AS capability_db_path, c.board AS capability_board,
               t.status AS task_status, t.current_run_id, t.assignee,
               t.claim_lock AS task_claim_lock,
               t.claim_expires AS task_claim_expires,
               t.worker_pid AS task_worker_pid,
               r.status AS run_status, r.ended_at, r.profile,
               r.claim_lock AS run_claim_lock,
               r.claim_expires AS run_claim_expires, r.worker_pid AS run_worker_pid
          FROM run_requester_capabilities c
          JOIN tasks t ON t.id = c.task_id
          JOIN task_runs r ON r.id = c.run_id
         WHERE c.run_id = ? AND c.task_id = ?
        """,
        (identity.run_id, identity.task_id),
    ).fetchone()
    if row is None:
        raise RequesterCapabilityError("requester run is no longer active")
    if (
        row["consumed_at"] is None
        or row["worker_pid"] != identity.worker_pid
        or row["worker_start_time"] != identity.worker_start_time
        or row["capability_profile"] != identity.profile
        or row["capability_claim_lock"] != identity.claim_lock
        or row["capability_db_path"] != identity.db_path
        or row["capability_board"] != identity.board
        or row["task_status"] != "running"
        or int(row["current_run_id"] or 0) != identity.run_id
        or row["assignee"] != identity.profile
        or row["task_claim_lock"] != identity.claim_lock
        or int(row["task_claim_expires"] or 0) <= now
        or int(row["task_worker_pid"] or 0) != identity.worker_pid
        or row["run_status"] != "running"
        or row["ended_at"] is not None
        or row["profile"] != identity.profile
        or row["run_claim_lock"] != identity.claim_lock
        or int(row["run_claim_expires"] or 0) <= now
        or int(row["run_worker_pid"] or 0) != identity.worker_pid
    ):
        raise RequesterCapabilityError(
            "requester run binding expired, changed, or is no longer active"
        )
    return identity


def _clear_requester_capability_for_tests() -> None:
    global _current_requester
    _current_requester = None
