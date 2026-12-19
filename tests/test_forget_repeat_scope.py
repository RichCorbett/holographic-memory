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
