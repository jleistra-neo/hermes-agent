"""Authenticated requester capability coverage for dispatched Kanban runs."""

from __future__ import annotations

import io
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_requester as requester
from tools import kanban_tools


def _create_temp_worker_profile(monkeypatch, tmp_path: Path) -> str:
    fake_home = tmp_path / "home"
    profile_home = fake_home / ".hermes" / "profiles" / "worker"
    profile_home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("HERMES_HOME", str(profile_home))
    return str(profile_home)


@pytest.fixture(autouse=True)
def _reset_requester_state():
    requester._clear_requester_capability_for_tests()
    yield
    requester._clear_requester_capability_for_tests()


@pytest.fixture
def claimed_run(tmp_path: Path):
    db_path = tmp_path / "kanban.db"
    conn = kb.connect(db_path=db_path)
    task_id = kb.create_task(conn, title="capability run", assignee="worker")
    task = kb.claim_task(conn, task_id, claimer=kb._claimer_id())
    assert task is not None
    assert task.current_run_id is not None
    try:
        yield conn, db_path, task
    finally:
        conn.close()


def _prepare_and_activate(conn, db_path: Path, task, *, now: int | None = None):
    now = int(time.time()) if now is None else now
    bootstrap = requester._prepare_requester_bootstrap(
        conn,
        task,
        db_path=db_path,
        board="default",
        now=now,
    )
    process_start = requester._process_start_time(os.getpid())
    assert process_start is not None
    kb._set_worker_pid(conn, task.id, os.getpid())
    requester._activate_requester_bootstrap(
        conn,
        bootstrap,
        worker_pid=os.getpid(),
        worker_start_time=process_start,
    )
    return bootstrap, process_start


def test_private_bootstrap_is_one_use_and_authorizes_exact_live_run(claimed_run):
    conn, db_path, task = claimed_run
    bootstrap, process_start = _prepare_and_activate(conn, db_path, task)
    frame = bootstrap.frame(worker_pid=os.getpid(), worker_start_time=process_start)

    requester._consume_requester_bootstrap_frame(
        frame,
        now=int(time.time()),
    )
    identity = requester.require_requester_for_run(
        conn, task.id, requested_board="default"
    )

    assert identity.task_id == task.id
    assert identity.run_id == task.current_run_id
    assert identity.profile == "worker"
    assert identity.db_path == str(db_path.resolve())

    requester._clear_requester_capability_for_tests()
    with pytest.raises(requester.RequesterCapabilityError, match="already consumed"):
        requester._consume_requester_bootstrap_frame(
            frame,
            now=int(time.time()),
        )


def test_manual_claim_without_scheduler_requirement_keeps_legacy_lifecycle(
    claimed_run, monkeypatch
):
    conn, db_path, task = claimed_run
    marker = conn.execute(
        "SELECT requester_required FROM task_runs WHERE id = ?",
        (task.current_run_id,),
    ).fetchone()
    assert marker is not None and marker["requester_required"] == 0
    assert requester.run_requires_requester(conn, task.id) is False

    monkeypatch.setenv("HERMES_KANBAN_DB", str(db_path))
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "default")
    monkeypatch.setenv("HERMES_KANBAN_TASK", task.id)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(task.current_run_id))
    monkeypatch.setenv("HERMES_KANBAN_CLAIM_LOCK", task.claim_lock or "")

    result = json.loads(
        kanban_tools._handle_complete({
            "task_id": task.id,
            "summary": "manual worker completion",
        })
    )

    assert result["task_id"] == task.id
    completed = kb.get_task(conn, task.id)
    assert completed is not None and completed.status == "done"


def test_legacy_run_schema_migrates_to_non_required_requesters(tmp_path: Path):
    db_path = tmp_path / "legacy-kanban.db"
    legacy = sqlite3.connect(db_path)
    legacy.execute(
        """
        CREATE TABLE task_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            task_id TEXT NOT NULL,
            profile TEXT,
            step_key TEXT,
            status TEXT NOT NULL,
            claim_lock TEXT,
            claim_expires INTEGER,
            worker_pid INTEGER,
            max_runtime_seconds INTEGER,
            last_heartbeat_at INTEGER,
            started_at INTEGER NOT NULL,
            ended_at INTEGER,
            outcome TEXT,
            summary TEXT,
            metadata TEXT,
            error TEXT
        )
        """
    )
    legacy.execute(
        "INSERT INTO task_runs (task_id, status, started_at) "
        "VALUES ('t_legacy', 'done', 1)"
    )
    legacy.commit()
    legacy.close()

    migrated = kb.connect(db_path=db_path)
    try:
        columns = {
            row["name"] for row in migrated.execute("PRAGMA table_info(task_runs)")
        }
        row = migrated.execute(
            "SELECT requester_required FROM task_runs WHERE task_id = 't_legacy'"
        ).fetchone()
    finally:
        migrated.close()

    assert "requester_required" in columns
    assert row is not None and row["requester_required"] == 0


def test_bootstrap_rejects_expiry_and_binding_substitution(claimed_run):
    conn, db_path, task = claimed_run
    bootstrap, process_start = _prepare_and_activate(
        conn, db_path, task, now=int(time.time()) - 120
    )
    frame = bootstrap.frame(worker_pid=os.getpid(), worker_start_time=process_start)

    with pytest.raises(requester.RequesterCapabilityError, match="expired"):
        requester._consume_requester_bootstrap_frame(
            frame,
            now=int(time.time()),
        )

    # A self-consistent frame edit still lacks a matching scheduler-minted row.
    payload = json.loads(frame)
    payload["task_id"] = "t_deadbeefdead"
    with pytest.raises(requester.RequesterCapabilityError, match="binding"):
        requester._consume_requester_bootstrap_frame(
            json.dumps(payload).encode("utf-8"),
            now=int(time.time()) - 119,
        )

    payload = json.loads(frame)
    payload["run_id"] = int(payload["run_id"]) + 1
    with pytest.raises(requester.RequesterCapabilityError, match="scheduler binding"):
        requester._consume_requester_bootstrap_frame(
            json.dumps(payload).encode("utf-8"),
            now=int(time.time()) - 119,
        )


def test_requester_refuses_pid_continuity_drift_and_board_isolation(
    claimed_run, monkeypatch
):
    conn, db_path, task = claimed_run
    bootstrap, process_start = _prepare_and_activate(conn, db_path, task)
    requester._consume_requester_bootstrap_frame(
        bootstrap.frame(worker_pid=os.getpid(), worker_start_time=process_start),
    )

    with pytest.raises(requester.RequesterCapabilityError, match="board"):
        requester.require_requester_for_run(
            conn, task.id, requested_board="another-board"
        )

    monkeypatch.setattr(
        requester, "_current_process_identity", lambda: (os.getpid(), process_start + 1)
    )
    with pytest.raises(requester.RequesterCapabilityError, match="continuity"):
        requester.require_requester_for_run(conn, task.id, requested_board="default")


def test_requester_refuses_live_worker_pid_replacement(claimed_run):
    conn, db_path, task = claimed_run
    bootstrap, process_start = _prepare_and_activate(conn, db_path, task)
    requester._consume_requester_bootstrap_frame(
        bootstrap.frame(worker_pid=os.getpid(), worker_start_time=process_start),
    )
    conn.execute(
        "UPDATE tasks SET worker_pid = ? WHERE id = ?",
        (os.getpid() + 1, task.id),
    )

    with pytest.raises(requester.RequesterCapabilityError, match="changed"):
        requester.require_requester_for_run(conn, task.id)


def test_terminal_transition_cleans_capability_and_prevents_replay(claimed_run):
    conn, db_path, task = claimed_run
    bootstrap, process_start = _prepare_and_activate(conn, db_path, task)
    frame = bootstrap.frame(worker_pid=os.getpid(), worker_start_time=process_start)
    requester._consume_requester_bootstrap_frame(
        frame,
    )

    assert kb.complete_task(
        conn,
        task.id,
        summary="done",
        expected_run_id=task.current_run_id,
    )
    assert (
        conn.execute(
            "SELECT 1 FROM run_requester_capabilities WHERE run_id = ?",
            (task.current_run_id,),
        ).fetchone()
        is None
    )
    with pytest.raises(requester.RequesterCapabilityError, match="no longer active"):
        requester.require_requester_for_run(conn, task.id, requested_board="default")

    requester._clear_requester_capability_for_tests()
    with pytest.raises(requester.RequesterCapabilityError):
        requester._consume_requester_bootstrap_frame(
            frame,
        )


def test_reclaim_and_replacement_invalidate_old_run_capability(claimed_run):
    conn, db_path, task = claimed_run
    bootstrap, process_start = _prepare_and_activate(conn, db_path, task)
    requester._consume_requester_bootstrap_frame(
        bootstrap.frame(worker_pid=os.getpid(), worker_start_time=process_start),
    )

    old_run_id = task.current_run_id
    with kb.write_txn(conn):
        conn.execute(
            "UPDATE tasks SET status='ready', claim_lock=NULL, claim_expires=NULL "
            "WHERE id=?",
            (task.id,),
        )
        assert kb._end_run(conn, task.id, outcome="reclaimed") == old_run_id
    replacement = kb.claim_task(conn, task.id, claimer="test-host:replacement")
    assert replacement is not None
    assert replacement.current_run_id != old_run_id

    with pytest.raises(requester.RequesterCapabilityError, match="no longer active"):
        requester.require_requester_for_run(conn, task.id, requested_board="default")
    assert (
        conn.execute(
            "SELECT 1 FROM run_requester_capabilities WHERE run_id = ?",
            (old_run_id,),
        ).fetchone()
        is None
    )


def test_different_process_with_forged_environment_cannot_complete_live_run(
    claimed_run,
):
    conn, db_path, task = claimed_run
    bootstrap, process_start = _prepare_and_activate(conn, db_path, task)
    assert bootstrap.token not in db_path.read_bytes().decode("latin1", errors="ignore")

    forged_env = dict(os.environ)
    forged_env.update({
        "HERMES_KANBAN_DB": str(db_path),
        "HERMES_KANBAN_BOARD": "default",
        "HERMES_KANBAN_TASK": task.id,
        "HERMES_KANBAN_RUN_ID": str(task.current_run_id),
        "HERMES_KANBAN_CLAIM_LOCK": task.claim_lock or "",
    })
    forged_env.pop(requester.BOOTSTRAP_ENV, None)
    helper = (
        "from tools import kanban_tools as kt; "
        f"print(kt._handle_complete({{'task_id': {task.id!r}, "
        "'summary': 'forged completion'}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", helper],
        cwd=str(Path(__file__).resolve().parents[2]),
        env=forged_env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout.strip())

    assert set(result) == {"error"}
    assert "authenticated requester capability" in result["error"]
    live_task = kb.get_task(conn, task.id)
    assert live_task is not None
    assert live_task.status == "running"


def test_valid_capability_drives_heartbeat_without_env_as_authority(
    claimed_run, monkeypatch
):
    conn, db_path, task = claimed_run
    bootstrap, process_start = _prepare_and_activate(conn, db_path, task)
    requester._consume_requester_bootstrap_frame(
        bootstrap.frame(worker_pid=os.getpid(), worker_start_time=process_start),
    )
    monkeypatch.setenv("HERMES_KANBAN_DB", str(db_path))
    monkeypatch.setenv("HERMES_KANBAN_TASK", task.id)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", "999999")
    monkeypatch.setenv("HERMES_KANBAN_CLAIM_LOCK", "forged-lock")

    result = json.loads(kanban_tools._handle_heartbeat({"task_id": task.id}))

    assert result["ok"] is True
    refreshed = kb.get_task(conn, task.id)
    assert refreshed is not None
    assert refreshed.current_run_id == task.current_run_id
    assert refreshed.claim_lock == task.claim_lock
    assert refreshed.last_heartbeat_at is not None


def test_bootstrap_crosses_real_process_stdin_and_cannot_be_replayed(claimed_run):
    conn, db_path, task = claimed_run
    helper = (
        "import json,sys; "
        "from hermes_cli import kanban_requester as r; "
        "from hermes_cli import kanban_db as kb; "
        "r.consume_requester_bootstrap_from_stdin(); "
        f"c=kb.connect(db_path=__import__('pathlib').Path({str(db_path)!r})); "
        f"i=r.require_requester_for_run(c,{task.id!r},requested_board='default'); "
        "print(json.dumps({'task_id':i.task_id,'run_id':i.run_id})); c.close()"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", helper],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=False,
        cwd=str(Path(__file__).resolve().parents[2]),
    )
    process_start = requester._process_start_time(proc.pid)
    assert process_start is not None
    bootstrap = requester._prepare_requester_bootstrap(
        conn,
        task,
        db_path=db_path,
        board="default",
    )
    kb._set_worker_pid(conn, task.id, proc.pid)
    requester._activate_requester_bootstrap(
        conn,
        bootstrap,
        worker_pid=proc.pid,
        worker_start_time=process_start,
    )
    stdout, stderr = proc.communicate(
        bootstrap.frame(worker_pid=proc.pid, worker_start_time=process_start),
        timeout=20,
    )

    assert proc.returncode == 0, stderr.decode("utf-8", errors="replace")
    assert json.loads(stdout)["run_id"] == task.current_run_id
    row = conn.execute(
        "SELECT consumed_at FROM run_requester_capabilities WHERE run_id = ?",
        (task.current_run_id,),
    ).fetchone()
    assert row is not None and row["consumed_at"] is not None


def test_default_spawn_delivers_capability_over_private_stdin(
    claimed_run, monkeypatch, tmp_path: Path
):
    conn, db_path, task = claimed_run
    bootstrap = requester._prepare_requester_bootstrap(
        conn, task, db_path=db_path, board="default"
    )
    captured: dict[str, Any] = {}

    class CaptureStdin(io.BytesIO):
        def close(self):
            captured["frame"] = self.getvalue()
            super().close()

    class FakeProc:
        pid = os.getpid()

        def __init__(self):
            self.stdin = CaptureStdin()

        def terminate(self):
            captured["terminated"] = True

    fake = FakeProc()

    def fake_popen(cmd, **kwargs):
        captured["env"] = kwargs["env"]
        captured["stdin_arg"] = kwargs["stdin"]
        return fake

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setattr(kb, "_process_start_time", lambda pid: 123456)
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    pid = kb._default_spawn(
        task,
        str(workspace),
        board="default",
        requester_bootstrap=bootstrap,
    )

    assert pid == os.getpid()
    assert captured["stdin_arg"] is subprocess.PIPE
    assert captured["env"][requester.BOOTSTRAP_ENV] == requester.BOOTSTRAP_STDIN_V1
    delivered = json.loads(captured["frame"])
    assert delivered["run_id"] == task.current_run_id
    assert delivered["worker_start_time"] == 123456
    assert (
        requester._requester_row(conn, task.current_run_id)["worker_pid"] == os.getpid()
    )


def test_default_spawn_real_process_consumes_capability_in_temp_hermes_home(
    claimed_run, monkeypatch, tmp_path: Path
):
    conn, db_path, task = claimed_run
    bootstrap = requester._prepare_requester_bootstrap(
        conn, task, db_path=db_path, board="default"
    )
    marker = tmp_path / "launched-worker.json"
    repo_root = Path(__file__).resolve().parents[2]
    hermes_home = _create_temp_worker_profile(monkeypatch, tmp_path)
    helper = (
        "import json,os,pathlib,sys; "
        f"sys.path.insert(0,{str(repo_root)!r}); "
        "from hermes_cli import main as _main; "
        "from hermes_cli import kanban_requester as r; "
        "i=r.current_requester_binding(); assert i is not None; "
        f"pathlib.Path({str(marker)!r}).write_text(json.dumps({{"
        "'task_id':i.task_id,'run_id':i.run_id,'profile':i.profile,"
        "'hermes_home':os.environ.get('HERMES_HOME'),"
        f"'bootstrap_env':os.environ.get({requester.BOOTSTRAP_ENV!r})}},sort_keys=True),"
        "encoding='utf-8')"
    )

    monkeypatch.setattr(
        kb, "_resolve_hermes_argv", lambda: [sys.executable, "-c", helper]
    )
    monkeypatch.setattr(kb, "_resolve_worker_cli_toolsets", lambda _home: None)
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    pid = kb._default_spawn(
        task,
        str(workspace),
        board="default",
        requester_bootstrap=bootstrap,
    )
    assert pid is not None
    _waited_pid, status = os.waitpid(pid, 0)

    assert os.waitstatus_to_exitcode(status) == 0, "\n".join(
        path.read_text(encoding="utf-8", errors="replace")
        for path in Path(hermes_home).rglob("*.log")
    )
    launched = json.loads(marker.read_text(encoding="utf-8"))
    assert launched == {
        "bootstrap_env": None,
        "hermes_home": hermes_home,
        "profile": "worker",
        "run_id": task.current_run_id,
        "task_id": task.id,
    }
    row = requester._requester_row(conn, task.current_run_id)
    assert row is not None and row["consumed_at"] is not None


def test_dispatch_claim_requires_requester_before_bootstrap_is_prepared(
    monkeypatch, tmp_path: Path
):
    _create_temp_worker_profile(monkeypatch, tmp_path)
    conn = kb.connect()
    workspace = tmp_path / "dispatch-workspace"
    workspace.mkdir()
    task_id = kb.create_task(
        conn,
        title="dispatch pre-mint requester requirement",
        assignee="worker",
        workspace_kind="dir",
        workspace_path=str(workspace),
    )
    observed: dict[str, Any] = {}

    def resolve_during_pre_mint(task, *, board=None):
        assert task.current_run_id is not None
        observed["capability_before_workspace"] = requester._requester_row(
            conn, task.current_run_id
        )
        observed["requires_requester"] = requester.run_requires_requester(conn, task.id)
        monkeypatch.setenv("HERMES_KANBAN_DB", str(kb.kanban_db_path()))
        monkeypatch.setenv("HERMES_KANBAN_BOARD", board or "default")
        monkeypatch.setenv("HERMES_KANBAN_TASK", task.id)
        monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(task.current_run_id))
        monkeypatch.setenv("HERMES_KANBAN_CLAIM_LOCK", task.claim_lock or "")
        observed["forged_completion"] = json.loads(
            kanban_tools._handle_complete({
                "task_id": task.id,
                "summary": "forged pre-mint completion",
            })
        )
        return workspace

    def capture_launch(task, resolved_workspace, *, requester_bootstrap=None):
        observed["bootstrap"] = requester_bootstrap
        observed["resolved_workspace"] = resolved_workspace
        return None

    monkeypatch.setattr(kb, "resolve_workspace", resolve_during_pre_mint)

    result = kb.dispatch_once(
        conn, spawn_fn=capture_launch, max_spawn=1, board="default"
    )

    assert observed["capability_before_workspace"] is None
    assert observed["requires_requester"] is True
    assert set(observed["forged_completion"]) == {"error"}
    assert (
        "authenticated requester capability" in observed["forged_completion"]["error"]
    )
    assert observed["bootstrap"] is not None
    assert observed["bootstrap"].task_id == task_id
    assert observed["resolved_workspace"] == str(workspace)
    assert [item[0] for item in result.spawned] == [task_id]
    launched_task = kb.get_task(conn, task_id)
    assert launched_task is not None and launched_task.status == "running"
    marker = conn.execute(
        "SELECT requester_required FROM task_runs WHERE id = ?",
        (launched_task.current_run_id,),
    ).fetchone()
    assert marker is not None and marker["requester_required"] == 1
    conn.close()


def test_dispatch_once_mints_capability_for_actual_launcher_path(
    monkeypatch, tmp_path: Path
):
    hermes_home = _create_temp_worker_profile(monkeypatch, tmp_path)
    conn = kb.connect()
    workspace = tmp_path / "dispatch-workspace"
    workspace.mkdir()
    task_id = kb.create_task(
        conn,
        title="dispatch capability integration",
        assignee="worker",
        workspace_kind="dir",
        workspace_path=str(workspace),
    )
    marker = tmp_path / "dispatched-worker.json"
    repo_root = Path(__file__).resolve().parents[2]
    helper = (
        "import json,os,pathlib,sys; "
        f"sys.path.insert(0,{str(repo_root)!r}); "
        "from hermes_cli import main as _main; "
        "from hermes_cli import kanban_requester as r; "
        "i=r.current_requester_binding(); assert i is not None; "
        f"pathlib.Path({str(marker)!r}).write_text(json.dumps({{"
        "'task_id':i.task_id,'run_id':i.run_id,'profile':i.profile,"
        "'hermes_home':os.environ.get('HERMES_HOME'),"
        f"'bootstrap_env':os.environ.get({requester.BOOTSTRAP_ENV!r})}},sort_keys=True),"
        "encoding='utf-8')"
    )
    monkeypatch.setattr(
        kb, "_resolve_hermes_argv", lambda: [sys.executable, "-c", helper]
    )
    monkeypatch.setattr(kb, "_resolve_worker_cli_toolsets", lambda _home: None)

    result = kb.dispatch_once(conn, max_spawn=1, board="default")
    assert [item[0] for item in result.spawned] == [task_id]
    launched_task = kb.get_task(conn, task_id)
    assert launched_task is not None
    assert launched_task.worker_pid is not None
    assert launched_task.current_run_id is not None
    _waited_pid, status = os.waitpid(launched_task.worker_pid, 0)

    assert os.waitstatus_to_exitcode(status) == 0, "\n".join(
        path.read_text(encoding="utf-8", errors="replace")
        for path in Path(hermes_home).rglob("*.log")
    )
    launched = json.loads(marker.read_text(encoding="utf-8"))
    assert launched["task_id"] == task_id
    assert launched["run_id"] == launched_task.current_run_id
    assert launched["profile"] == "worker"
    assert launched["hermes_home"] == hermes_home
    assert launched["bootstrap_env"] is None
    row = requester._requester_row(conn, launched_task.current_run_id)
    assert row is not None and row["consumed_at"] is not None
    conn.close()


def test_crashed_worker_cleanup_removes_unconsumed_capability(claimed_run, monkeypatch):
    conn, db_path, task = claimed_run
    bootstrap = requester._prepare_requester_bootstrap(
        conn, task, db_path=db_path, board="default"
    )
    worker_pid = 987654
    kb._set_worker_pid(conn, task.id, worker_pid)
    requester._activate_requester_bootstrap(
        conn,
        bootstrap,
        worker_pid=worker_pid,
        worker_start_time=123456,
    )
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    monkeypatch.setattr(kb, "_classify_worker_exit", lambda _pid: ("unknown", None))

    assert kb.detect_crashed_workers(conn) == [task.id]
    assert requester._requester_row(conn, task.current_run_id) is None


def test_requester_rejects_profile_task_and_database_isolation(claimed_run, tmp_path):
    conn, db_path, task = claimed_run
    bootstrap, process_start = _prepare_and_activate(conn, db_path, task)
    frame = bootstrap.frame(worker_pid=os.getpid(), worker_start_time=process_start)
    wrong_profile = json.loads(frame)
    wrong_profile["profile"] = "another-profile"
    with pytest.raises(requester.RequesterCapabilityError, match="binding"):
        requester._consume_requester_bootstrap_frame(
            json.dumps(wrong_profile).encode("utf-8"),
        )

    identity = requester._consume_requester_bootstrap_frame(
        frame,
    )
    other_task_id = kb.create_task(
        conn, title="other profile task", assignee="another-profile"
    )
    with pytest.raises(requester.RequesterCapabilityError, match="task"):
        requester.require_requester_for_run(conn, other_task_id)

    other_conn = kb.connect(db_path=tmp_path / "other-board.db")
    try:
        with pytest.raises(requester.RequesterCapabilityError, match="database"):
            requester.require_requester_for_run(other_conn, identity.task_id)
    finally:
        other_conn.close()
