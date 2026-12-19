"""Regression tests for Audit 3.3 and N3: post-commit forget handling, store-scoped repeat history, and monotonic turns."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from holomem import config
from holomem import journal as journal_mod
from holomem.memory import Context, Memory
from holomem.state import State
from holomem.tools import Tools


def _open(home: Path, db_path: Path, state: State) -> tuple[Memory, Tools]:
    cfg = config.load(home)
    mem = Memory(cfg, db_path)
    ctx = Context(client="claude-code", session_id="s1", cwd=str(db_path.parent))
    return mem, Tools(mem, ctx, state)


def test_memory_forget_succeeds_and_drops_all_cached_ids_when_state_forget_raises(tmp_path, monkeypatch):
    """A3.3: a post-commit state.forget_fact() error must not fail memory_forget, skip drop_cached, or skip journal."""
    home = tmp_path / "holo"
    state = State(home / "state.db")
    mem, tools = _open(home, home / "memory_store.db", state)
    try:
        keep = tools.memory_add({"content": "The billing service deploys to staging with systemd.", "origin": "said"})["fact_id"]
        copy = tools.memory_add({"content": "Billing deploys to staging via systemd.", "origin": "said"})["fact_id"]
        tools.memory_merge({"fact_id": keep, "from": [copy]})

        dropped: list[int] = []
        real_drop = mem.retriever.drop_cached

        def _track_drop(fid: int) -> None:
            dropped.append(fid)
            real_drop(fid)

        journal_called = False
        real_forget_links = journal_mod.forget_links

        def _track_links(m, s):
            nonlocal journal_called
            journal_called = True
            return real_forget_links(m, s)

        monkeypatch.setattr(mem.retriever, "drop_cached", _track_drop)
        monkeypatch.setattr(journal_mod, "forget_links", _track_links)
        monkeypatch.setattr(state, "forget_fact", lambda *_a, **_k: (_ for _ in ()).throw(sqlite3.OperationalError("database is locked")))

        result = tools.memory_forget({"fact_id": keep})
        assert result["forgotten"] is True
        assert set(dropped) >= {keep, copy}
        assert journal_called is True
        assert mem.store.count_facts() == 0
    finally:
        mem.close()
        state.close()


def test_forget_fact_scopes_repeat_history_to_its_own_project_store(tmp_path):
    """N3: forgetting fact #1 in project A must not clear project B's (or wildcard-named project C's) repeat history."""
    home = tmp_path / "holo"
    state = State(home / "state.db")
    db_a = tmp_path / "proj_a" / "memory_store.db"
    db_b = tmp_path / "proj_b" / "memory_store.db"
    db_c = tmp_path / "proj_100%" / "memory_store.db"
    mem_a, tools_a = _open(home, db_a, state)
    try:
        fid_a = tools_a.memory_add({"content": "Project A uses PostgreSQL 16.", "origin": "said"})["fact_id"]
        assert fid_a == 1

        sess_a = f"claude-code|s1|{db_a}"
        sess_b = f"claude-code|s1|{db_b}"
        sess_c = f"claude-code|s1|{db_c}"
        assert state.remember(sess_a, [(1, "aaaa1111bbbb")], turn=3)
        assert state.remember(sess_b, [(1, "cccc2222dddd")], turn=4)
        assert state.remember(sess_c, [(1, "eeee3333ffff")], turn=5)

        tools_a.memory_forget({"fact_id": 1})

        assert state.seen(sess_a) == {}
        assert state.seen(sess_b) == {(1, "cccc2222dddd"): 4}
        assert state.seen(sess_c) == {(1, "eeee3333ffff"): 5}

        # Backward compatibility: db=None clears remaining rows for fact_id across all sessions.
        state.forget_fact(1)
        assert state.seen(sess_b) == {}
        assert state.seen(sess_c) == {}
    finally:
        mem_a.close()
        state.close()


def test_state_remember_turn_is_monotonic_under_out_of_order_writes(tmp_path):
    """N3: out-of-order concurrent hook turns must not roll recalled.turn backward."""
    state = State(tmp_path / "state.db")
    try:
        session = f"claude-code|s1|{tmp_path / 'memory_store.db'}"
        assert state.remember(session, [(1, "rev1")], turn=2)
        assert state.remember(session, [(1, "rev1")], turn=1)
        assert state.seen(session)[(1, "rev1")] == 2

        assert state.remember(session, [(1, "rev1")], turn=5)
        assert state.seen(session)[(1, "rev1")] == 5
    finally:
        state.close()


def test_forget_fact_does_not_wipe_pipe_containing_store_path_with_matching_suffix(tmp_path):
    """ACE fd-5: a store whose path contains '|' and ends with '|{db_a}' must not be cleared when forgetting in db_a."""
    state = State(tmp_path / "state.db")
    try:
        db_a = "/tmp/a/memory_store.db"
        db_pipe = f"/tmp/p|{db_a}"
        sess_a = f"claude-code|s1|{db_a}"
        sess_pipe = f"claude-code|s1|{db_pipe}"
        assert state.remember(sess_a, [(1, "aaaa1111bbbb")], turn=2)
        assert state.remember(sess_pipe, [(1, "cccc2222dddd")], turn=3)

        state.forget_fact(1, db=db_a)
        assert state.seen(sess_a) == {}
        assert state.seen(sess_pipe) == {(1, "cccc2222dddd"): 3}

        # Re-add sess_a and verify forgetting in db_pipe clears only sess_pipe.
        assert state.remember(sess_a, [(1, "aaaa1111bbbb")], turn=4)
        state.forget_fact(1, db=db_pipe)
        assert state.seen(sess_pipe) == {}
        assert state.seen(sess_a) == {(1, "aaaa1111bbbb"): 4}
    finally:
        state.close()


def test_memory_forget_continues_state_cleanup_for_remaining_merged_copies_after_mid_loop_error(
    tmp_path, monkeypatch, caplog
):
    """Dissent medium: a transient state.forget_fact() error on one id must still attempt remaining merged_copies
    and warn only once per memory_forget call."""
    home = tmp_path / "holo"
    state = State(home / "state.db")
    db = home / "memory_store.db"
    mem, tools = _open(home, db, state)
    try:
        keep = tools.memory_add({"content": "The billing service deploys to staging with systemd.", "origin": "said"})["fact_id"]
        copy1 = tools.memory_add({"content": "Billing deploys to staging via systemd.", "origin": "said"})["fact_id"]
        copy2 = tools.memory_add({"content": "Staging billing deploys with systemd.", "origin": "said"})["fact_id"]
        tools.memory_merge({"fact_id": keep, "from": [copy1, copy2]})

        sess = f"claude-code|s1|{db}"
        assert state.remember(sess, [(keep, "r0"), (copy1, "r1"), (copy2, "r2")], turn=2)

        real_forget = state.forget_fact
        attempted: list[int] = []

        def _flaky_forget(fid: int, *, db: str | None = None) -> None:
            attempted.append(fid)
            if fid in (keep, copy1):
                raise sqlite3.OperationalError("database is locked")
            return real_forget(fid, db=db)

        monkeypatch.setattr(state, "forget_fact", _flaky_forget)

        with caplog.at_level("WARNING", logger="holomem"):
            result = tools.memory_forget({"fact_id": keep})

        assert result["forgotten"] is True
        assert set(attempted) == {keep, copy1, copy2}
        assert (copy2, "r2") not in state.seen(sess)
        warnings = [r for r in caplog.records if "repeat history not cleared" in r.getMessage()]
        assert len(warnings) == 1
    finally:
        mem.close()
        state.close()


def test_forget_fact_clears_repeat_history_when_session_id_contains_pipe(tmp_path):
    """ACE fd-5 (Option b): explicit db column ensures a pipe-containing session_id ('s|1') still clears on forget."""
    from holomem.recall import recall

    home = tmp_path / "holo"
    state = State(home / "state.db")
    db_a = tmp_path / "proj_a" / "memory_store.db"
    db_b = tmp_path / "proj_b" / "memory_store.db"
    cfg = config.load(home)
    mem_a = Memory(cfg, db_a)
    ctx_a = Context(client="claude-code", session_id="s|1", cwd=str(db_a.parent))
    tools_a = Tools(mem_a, ctx_a, state)
    try:
        fid_a = tools_a.memory_add({"content": "The billing service deploys to staging with systemd.", "origin": "said"})["fact_id"]
        assert fid_a == 1
        block = recall(mem_a, state, ctx_a, "How does the billing service deploy?")
        assert "billing" in block
        sess_a = f"claude-code|s|1|{db_a}"
        assert len(state.seen(sess_a)) == 1

        sess_b = f"claude-code|s|1|{db_b}"
        assert state.remember(sess_b, [(1, "otherrev1234")], turn=2, db=str(db_b))

        tools_a.memory_forget({"fact_id": 1})
        assert state.seen(sess_a) == {}
        assert state.seen(sess_b) == {(1, "otherrev1234"): 2}
    finally:
        mem_a.close()
        state.close()


def test_state_migration_backfills_recalled_db_column_on_existing_state_db(tmp_path):
    """Existing state.db without recalled.db is migrated in-place and backfilled so scoped forget works."""
    path = tmp_path / "state.db"
    db_a = str(tmp_path / "proj_a" / "memory_store.db")
    db_b = str(tmp_path / "proj_b" / "memory_store.db")
    sess_a = f"claude-code|s1|{db_a}"
    sess_b = f"claude-code|s1|{db_b}"

    conn = sqlite3.connect(str(path), isolation_level=None)
    try:
        conn.executescript(
            "CREATE TABLE turns (session TEXT PRIMARY KEY, turn INTEGER NOT NULL, touched REAL NOT NULL);"
            "CREATE TABLE recalled (session TEXT NOT NULL, fact_id INTEGER NOT NULL, rev TEXT NOT NULL, "
            "turn INTEGER NOT NULL, PRIMARY KEY (session, fact_id, rev));"
            "CREATE TABLE backoff (name TEXT PRIMARY KEY, until REAL NOT NULL, pause REAL NOT NULL DEFAULT 0, "
            "error TEXT NOT NULL DEFAULT '');"
            "CREATE TABLE rerank_speed (name TEXT NOT NULL, sample REAL NOT NULL, at REAL NOT NULL);"
            "CREATE INDEX rerank_speed_name ON rerank_speed (name, at);"
            "CREATE TABLE attempts (attempt_id TEXT PRIMARY KEY, session TEXT NOT NULL, client TEXT NOT NULL, "
            "db TEXT NOT NULL, created REAL NOT NULL);"
            "CREATE INDEX attempts_db ON attempts (db, created);"
        )
        conn.execute("INSERT INTO recalled (session, fact_id, rev, turn) VALUES (?, 1, 'r1', 2)", (sess_a,))
        conn.execute("INSERT INTO recalled (session, fact_id, rev, turn) VALUES (?, 1, 'r2', 3)", (sess_b,))
    finally:
        conn.close()

    state = State(path)
    try:
        cols = {r[1] for r in state._conn.execute("PRAGMA table_info(recalled)")}
        assert "db" in cols
        state.forget_fact(1, db=db_a)
        assert state.seen(sess_a) == {}
        assert state.seen(sess_b) == {(1, "r2"): 3}
    finally:
        state.close()
