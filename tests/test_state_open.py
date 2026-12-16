"""Opening state.db (every hook does) writes as little as it can. Seen on the Windows CI runner (2026-10-31): a hook
stood more than 5 s in State() and its deadline cut it. A new state.db made its tables one statement at a time, each
its own transaction: in rollback mode each creates and deletes a journal file, which on Windows can wait on the virus
scanner. Now the tables come in one transaction."""
from __future__ import annotations

import sqlite3
import time

import pytest

import holomem.state as state_module
from holomem.state import State, _busy


@pytest.fixture
def statements(monkeypatch):
    """Each statement a State's connection runs, by its first word."""
    seen: list[str] = []
    connect = sqlite3.connect

    def traced(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.set_trace_callback(lambda sql: seen.append(sql.split()[0].upper().rstrip(";") if sql.strip() else ""))
        return conn

    monkeypatch.setattr(state_module.sqlite3, "connect", traced)
    return seen


def transactions(seen: list[str]) -> list[list[str]]:
    """The write statements run outside BEGIN … COMMIT each count as one transaction; a BEGIN … COMMIT as one."""
    found, open_one = [], None
    for word in seen:
        if word == "BEGIN":
            open_one = []
        elif word in ("COMMIT", "END"):
            found.append(open_one or [])
            open_one = None
        elif word in ("CREATE", "INSERT", "UPDATE", "DELETE", "DROP", "ALTER"):
            if open_one is None:
                found.append([word])
            else:
                open_one.append(word)
    return found


def test_a_new_state_makes_its_tables_in_one_transaction(tmp_path, statements):
    State(tmp_path / "state.db").close()
    made = transactions(statements)
    assert len(made) == 1 and made[0].count("CREATE") >= 7, statements


def test_a_state_db_an_older_release_made_is_brought_up_and_kept(tmp_path):
    """A state.db from before (tables, no version mark) keeps its rows; it is marked once and then only read."""
    path = tmp_path / "state.db"
    conn = sqlite3.connect(path)
    conn.executescript("CREATE TABLE turns (session TEXT PRIMARY KEY, turn INTEGER NOT NULL, touched REAL NOT NULL);"
                       "INSERT INTO turns VALUES ('s1', 4, 0);")
    conn.close()
    state = State(path)
    try:
        assert state.next_turn("s1") == 5
    finally:
        state.close()


def test_next_turn_respects_wait_budget_under_exclusive_lock(tmp_path):
    """State.next_turn(wait=0.1) must not stall on _BUSY_MS (5 s) or raise on its fallback SELECT under EXCLUSIVE."""
    path = tmp_path / "state.db"
    state = State(path)
    assert state.next_turn("s1") == 1

    writer = sqlite3.connect(path, isolation_level=None)
    writer.execute("BEGIN EXCLUSIVE")
    started = time.monotonic()
    try:
        turn = state.next_turn("s1", wait=0.1)
    finally:
        elapsed = time.monotonic() - started
        writer.execute("ROLLBACK")
        writer.close()
        state.close()

    assert turn is None
    assert elapsed < 1.0, elapsed  # ~0.10s idle -> ~10x margin (vs 5s _BUSY_MS)


def test_seen_respects_wait_budget_under_exclusive_lock(tmp_path):
    """State.seen(wait=0.1) must not stall 5 s or raise under EXCLUSIVE."""
    path = tmp_path / "state.db"
    state = State(path)
    state.remember("s1", [(1, "abc")], turn=50)

    writer = sqlite3.connect(path, isolation_level=None)
    writer.execute("BEGIN EXCLUSIVE")
    started = time.monotonic()
    try:
        seen = state.seen("s1", wait=0.1)
    finally:
        elapsed = time.monotonic() - started
        writer.execute("ROLLBACK")
        writer.close()
        state.close()

    assert seen == {}
    assert elapsed < 1.0, elapsed  # ~0.10s idle -> ~10x margin (vs 5s _BUSY_MS)


def test_recall_does_not_suppress_fact_when_state_db_is_locked(tmp_path, monkeypatch):
    """When state.db cannot be read, a fact recalled on an earlier turn is still recalled within budget."""
    from holomem import config
    from holomem.memory import Context, open_memory
    from holomem.recall import Budget, recall, revision

    home = tmp_path / "holo"
    home.mkdir()
    monkeypatch.setenv("HOLOMEM_HOME", str(home))
    cfg = config.load()
    ctx = Context(client="claude-code", session_id="s1")
    memory = open_memory(cfg, ctx)
    state = State(cfg.state_path)
    try:
        fid = memory.store.add_fact("Bob runs a bakery on the corner")
        session = f"{ctx.client}|{ctx.session_id}|{memory.path}"
        for _ in range(50):
            turn = state.next_turn(session)
        fact = memory.store.list_facts()[0]
        state.remember(session, [revision(fact)], turn)
        assert turn == 50
        assert recall(memory, state, ctx, "Who runs the bakery?", Budget.seconds(2.0)) == ""

        holder = sqlite3.connect(cfg.state_path, isolation_level=None)
        holder.execute("BEGIN EXCLUSIVE")
        started = time.monotonic()
        try:
            block_a = recall(memory, state, ctx, "Who runs the bakery?", Budget.seconds(2.0))
        finally:
            elapsed_a = time.monotonic() - started
            if holder.in_transaction:
                holder.execute("ROLLBACK")
            holder.close()
        assert f"#{fid}" in block_a
        assert elapsed_a < 2.0, elapsed_a  # ~0.25s idle (incl. 0.2s wait) -> ~8x margin (vs 5s _BUSY_MS)

        holder2 = sqlite3.connect(cfg.state_path, isolation_level=None)
        holder2.execute("BEGIN EXCLUSIVE")
        orig_next_turn = state.next_turn
        released = False

        def release_after_next_turn(*args, **kwargs):
            nonlocal released
            turn_out = orig_next_turn(*args, **kwargs)
            assert turn_out is None
            if holder2.in_transaction:
                holder2.execute("ROLLBACK")
                released = True
            return turn_out

        monkeypatch.setattr(state, "next_turn", release_after_next_turn)
        try:
            block_b = recall(memory, state, ctx, "Who runs the bakery?", Budget.seconds(2.0))
        finally:
            if holder2.in_transaction:
                holder2.execute("ROLLBACK")
            holder2.close()
        assert released
        assert f"#{fid}" in block_b
    finally:
        state.close()
        memory.close()


def test_next_turn_and_state_open_respect_monotonic_wait_under_exclusive_lock(tmp_path):
    """State(..., wait=...) on open and State.next_turn(wait=...) respect monotonic wall time under EXCLUSIVE."""
    path = tmp_path / "state.db"
    State(path).close()

    holder = sqlite3.connect(path, isolation_level=None)
    holder.execute("BEGIN EXCLUSIVE")
    try:
        t0 = time.monotonic()
        with pytest.raises(sqlite3.OperationalError) as exc_open:
            State(path, wait=0.15)
        elapsed_open = time.monotonic() - t0
    finally:
        holder.execute("ROLLBACK")
        holder.close()

    assert (exc_open.value.sqlite_errorcode & 0xff) == sqlite3.SQLITE_BUSY
    assert elapsed_open < 1.0, elapsed_open  # ~0.16s idle -> ~6.2x margin (vs 5s _BUSY_MS)

    state = State(path)
    assert state.next_turn("s1") == 1
    holder2 = sqlite3.connect(path, isolation_level=None)
    holder2.execute("BEGIN EXCLUSIVE")
    try:
        t1 = time.monotonic()
        turn = state.next_turn("s1", wait=0.2)
        elapsed_turn = time.monotonic() - t1
    finally:
        holder2.execute("ROLLBACK")
        holder2.close()
        state.close()

    assert turn is None
    assert elapsed_turn < 1.0, elapsed_turn  # ~0.20s idle -> ~5.0x margin (vs 5s _BUSY_MS)


def test_next_turn_reads_without_writing_under_reserved_lock(tmp_path):
    """Under BEGIN IMMEDIATE (RESERVED lock), State.next_turn reads the current turn + 1 without advancing it."""
    path = tmp_path / "state.db"
    state = State(path)
    assert state.next_turn("s1") == 1

    writer = sqlite3.connect(path, isolation_level=None)
    writer.execute("BEGIN IMMEDIATE")
    started = time.monotonic()
    try:
        turn = state.next_turn("s1", wait=0.1)
        elapsed = time.monotonic() - started
    finally:
        writer.execute("ROLLBACK")
        writer.close()

    try:
        assert turn == 2
        assert elapsed < 1.0, elapsed  # ~0.11s idle -> ~9x margin (vs 5s _BUSY_MS)
        assert state.next_turn("s1") == 2
    finally:
        state.close()


def test_busy_state_treats_pause_status_conservatively_in_hook_mode(tmp_path):
    """Finding 4: when state.db is locked under BEGIN EXCLUSIVE in hook mode, paused() returns True conservatively."""
    path = tmp_path / "state.db"
    state = State(path, wait=0.1)
    try:
        assert not state.paused("ep")
        holder = sqlite3.connect(path, isolation_level=None)
        holder.execute("BEGIN EXCLUSIVE")
        try:
            with pytest.raises(sqlite3.OperationalError):
                state.backoff("ep")
            assert state.paused("ep") is True
        finally:
            holder.execute("ROLLBACK")
            holder.close()
    finally:
        state.close()


def test_missing_index_with_shared_reader_fails_busy_and_recovers(tmp_path):
    """A partial-schema state.db under a held shared reader fails busy cleanly (no open tx or lock leak) and upgrades once released."""
    path = tmp_path / "state.db"
    State(path).close()
    reader = sqlite3.connect(path, isolation_level=None)
    reader.execute("DROP INDEX rerank_speed_name")
    reader.execute("BEGIN")
    reader.execute("SELECT * FROM turns").fetchall()
    try:
        with pytest.raises(sqlite3.OperationalError) as exc_info:
            State(path, wait=0.05)
        assert _busy(exc_info.value)
        assert "cannot start a transaction within a transaction" not in str(exc_info.value)

        # No leftover writer lock: another connection can still take a shared read lock immediately.
        other = sqlite3.connect(path, isolation_level=None, timeout=0.0)
        try:
            other.execute("BEGIN")
            other.execute("SELECT * FROM turns").fetchall()
            other.execute("ROLLBACK")
        finally:
            other.close()
    finally:
        reader.execute("ROLLBACK")
        reader.close()

    repaired = State(path)
    try:
        idx = repaired._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = 'rerank_speed_name'"
        ).fetchone()
        assert idx is not None
    finally:
        repaired.close()


def test_legacy_pauses_with_shared_reader_fails_busy_and_migrates(tmp_path):
    """A state.db with unmigrated legacy `pauses` rows under a shared reader fails busy cleanly and migrates after release."""
    path = tmp_path / "state.db"
    State(path).close()
    reader = sqlite3.connect(path, isolation_level=None)
    reader.execute("CREATE TABLE pauses (name TEXT PRIMARY KEY, until REAL NOT NULL)")
    reader.execute("INSERT INTO pauses VALUES ('embed', ?)", (time.time() + 120.0,))
    reader.execute("BEGIN")
    reader.execute("SELECT * FROM pauses").fetchall()
    try:
        with pytest.raises(sqlite3.OperationalError) as exc_info:
            State(path, wait=0.05)
        assert _busy(exc_info.value)
        assert "cannot start a transaction within a transaction" not in str(exc_info.value)
    finally:
        reader.execute("ROLLBACK")
        reader.close()

    migrated = State(path)
    try:
        assert migrated.backoff("embed") is not None
        assert migrated._conn.execute("SELECT COUNT(*) FROM pauses").fetchone()[0] == 0
    finally:
        migrated.close()


def test_tx_rollback_failure_closes_connection_without_retry(tmp_path, monkeypatch):
    """If COMMIT fails and ROLLBACK fails too, _tx() closes the connection and raises DatabaseError so _run_within does not retry."""
    path = tmp_path / "state.db"
    real_connect = sqlite3.connect
    begin_calls = 0
    closed = False

    class ProxyConn:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def execute(self, sql, *args, **kwargs):
            nonlocal begin_calls
            if sql == "BEGIN IMMEDIATE":
                begin_calls += 1
            if sql == "COMMIT":
                raise sqlite3.OperationalError("database is locked")
            if sql == "ROLLBACK":
                raise sqlite3.OperationalError("cannot rollback - disk full")
            return self._inner.execute(sql, *args, **kwargs)

        def close(self):
            nonlocal closed
            closed = True
            return self._inner.close()

    monkeypatch.setattr(state_module.sqlite3, "connect", lambda *a, **kw: ProxyConn(real_connect(*a, **kw)))

    with pytest.raises(sqlite3.DatabaseError, match="rollback failed"):
        State(path, wait=0.2)
    assert begin_calls == 1
    assert closed is True


def test_next_turn_and_remember_under_shared_reader_in_hook_mode(tmp_path):
    """Under a held shared reader in hook mode, next_turn falls back to reading and remember returns False cleanly."""
    path = tmp_path / "state.db"
    setup = State(path)
    assert setup.next_turn("s1") == 1
    setup.close()

    state = State(path, wait=0.05)
    reader = sqlite3.connect(path, isolation_level=None)
    reader.execute("BEGIN")
    reader.execute("SELECT * FROM turns").fetchall()
    try:
        turn = state.next_turn("s1", wait=0.05)
        assert turn == 2
        assert state._conn.in_transaction is False
        assert state.remember("s1", [(1, "abc")], turn, wait=0.05) is False
        assert state._conn.in_transaction is False
    finally:
        reader.execute("ROLLBACK")
        reader.close()
        state.close()
