"""Tests for the holographic MemoryStore shared-connection registry.

MemoryStore instances pointing at the same database file must share one
process-wide SQLite connection and one re-entrant lock. Several stores of
one database coexist in a single process (an agent and its subagents, a
server and its catch-up); when each instance owned a private connection they raced as
independent WAL writers and intermittently failed with "database is locked".

Covers: connection sharing/refcounting, close() semantics, cross-instance
visibility, concurrent multi-instance writers, and write-lock release after
a failed write.
"""

import sqlite3
import threading

import pytest

from holomem.engine.store import MemoryStore, text_hash

@pytest.fixture(autouse=True)
def _clean_shared_registry():
    """Each test starts and ends with an empty shared-connection registry."""
    # Drop any leakage from earlier tests in the same process.
    for entry in list(MemoryStore._shared.values()):
        try:
            entry["conn"].close()
        except sqlite3.Error:
            pass
    MemoryStore._shared.clear()
    yield
    leaked = list(MemoryStore._shared)
    for entry in list(MemoryStore._shared.values()):
        try:
            entry["conn"].close()
        except sqlite3.Error:
            pass
    MemoryStore._shared.clear()
    assert not leaked, f"test leaked shared connections: {leaked}"

@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "memory_store.db"

class TestSharedConnection:
    def test_same_path_shares_one_connection(self, db_path):
        a = MemoryStore(db_path)
        b = MemoryStore(db_path)
        try:
            assert a._conn is b._conn
            assert a._lock is b._lock
            assert len(MemoryStore._shared) == 1
            assert MemoryStore._shared[str(a.db_path)]["refs"] == 2
        finally:
            a.close()
            b.close()

    def test_different_paths_get_distinct_connections(self, tmp_path):
        a = MemoryStore(tmp_path / "one.db")
        b = MemoryStore(tmp_path / "two.db")
        try:
            assert a._conn is not b._conn
            assert len(MemoryStore._shared) == 2
        finally:
            a.close()
            b.close()

    @pytest.mark.require_symlinks
    def test_symlinked_path_shares_connection(self, tmp_path):
        """A symlink to the same DB file must hit the same registry entry —
        otherwise two connections to one file silently reintroduce the
        multi-writer contention the registry exists to prevent."""
        real_dir = tmp_path / "real"
        real_dir.mkdir()
        link_dir = tmp_path / "link"
        link_dir.symlink_to(real_dir)

        a = MemoryStore(real_dir / "memory_store.db")
        b = MemoryStore(link_dir / "memory_store.db")
        try:
            assert a._conn is b._conn
            assert len(MemoryStore._shared) == 1
        finally:
            a.close()
            b.close()

    def test_writes_visible_across_instances(self, db_path):
        a = MemoryStore(db_path)
        b = MemoryStore(db_path)
        try:
            fact_id = a.add_fact("Atlas likes shared connections", category="test")
            facts = b.list_facts(category="test")
            assert [f["fact_id"] for f in facts] == [fact_id]
        finally:
            a.close()
            b.close()

class TestCloseSemantics:
    def test_closing_one_instance_keeps_sibling_alive(self, db_path):
        a = MemoryStore(db_path)
        b = MemoryStore(db_path)
        a.close()
        try:
            # The shared connection must survive the sibling's close().
            fact_id = b.add_fact("survivor write")
            assert fact_id > 0
        finally:
            b.close()

    def test_last_close_releases_connection(self, db_path):
        a = MemoryStore(db_path)
        b = MemoryStore(db_path)
        conn = a._conn
        a.close()
        b.close()
        assert MemoryStore._shared == {}
        with pytest.raises(sqlite3.ProgrammingError):
            conn.execute("SELECT 1")

    def test_close_is_idempotent(self, db_path):
        a = MemoryStore(db_path)
        b = MemoryStore(db_path)
        a.close()
        a.close()  # double close must not steal b's reference
        try:
            b.add_fact("still alive after double close")
            assert MemoryStore._shared[str(b.db_path)]["refs"] == 1
        finally:
            b.close()

    def test_context_manager_releases_reference(self, db_path):
        with MemoryStore(db_path) as store:
            store.add_fact("context managed")
        assert MemoryStore._shared == {}

    def test_reopen_after_full_close(self, db_path):
        with MemoryStore(db_path) as store:
            store.add_fact("first lifetime")
        with MemoryStore(db_path) as store:
            facts = store.list_facts()
        assert [f["content"] for f in facts] == ["first lifetime"]

class TestConcurrency:
    def test_concurrent_multi_instance_writers(self, db_path):
        """Many instances writing from many threads must never hit
        'database is locked' — the failure mode of per-instance connections."""
        n_threads, n_facts = 8, 15
        errors: list[BaseException] = []

        def writer(idx: int) -> None:
            store = MemoryStore(db_path)
            try:
                for i in range(n_facts):
                    store.add_fact(f"fact thread={idx} seq={i}", category="load")
            except BaseException as exc:  # noqa: BLE001 - recorded for assert
                errors.append(exc)
            finally:
                store.close()

        threads = [threading.Thread(target=writer, args=(i,)) for i in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"concurrent writers failed: {errors[:3]}"
        with MemoryStore(db_path) as store:
            facts = store.list_facts(category="load", limit=500)
        assert len(facts) == n_threads * n_facts
        assert MemoryStore._shared == {}

    def test_failed_write_does_not_pin_write_lock(self, db_path, monkeypatch):
        """A write that raises mid-method must not leave an open transaction
        holding the SQLite write lock (autocommit isolation_level=None)."""
        broken = MemoryStore(db_path)
        sibling = MemoryStore(db_path)
        try:
            monkeypatch.setattr(
                MemoryStore,
                "_invalidate_bank",
                lambda self, category: (_ for _ in ()).throw(RuntimeError("boom")),
            )
            with pytest.raises(RuntimeError, match="boom"):
                broken.add_fact("write that fails after the INSERT")
            monkeypatch.undo()
            # Atomic: the INSERT before the failure was rolled back with the rest.
            assert broken.list_facts() == []

            # No dangling transaction: the connection reports autocommit state
            # and the sibling can write immediately.
            assert broken._conn.in_transaction is False
            sibling.add_fact("sibling write right after the failure")
        finally:
            broken.close()
            sibling.close()


FACT = "The berry farm opens on Saturdays."


def _count(path) -> int:
    """Facts as a separate, new connection sees them: what a second process or a reopen would find."""
    other = sqlite3.connect(str(path))
    try:
        return other.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
    finally:
        other.close()


def _fail_in_tx_and_lose_the_rollback(store, *, deny_rollback: bool) -> None:
    """The body of a write raises ValueError; with *deny_rollback* SQLite refuses the ROLLBACK that follows (a full
    disk, an I/O error), then lets statements through again."""
    conn = store._conn
    conn.set_authorizer(lambda op, name, *_: sqlite3.SQLITE_DENY
                        if deny_rollback and op == sqlite3.SQLITE_TRANSACTION and name == "ROLLBACK" else sqlite3.SQLITE_OK)
    try:
        with pytest.raises(ValueError, match="body failed"):
            with store._tx():
                raise ValueError("body failed")
    finally:
        try:
            conn.set_authorizer(None)
        except sqlite3.ProgrammingError:
            pass  # closed: the store gave up that connection, there is nothing left to let through


class _StuckConnection(sqlite3.Connection):
    """A connection that, while *stuck*, cannot be closed: the rollback and the close of a broken disk both fail."""
    stuck = False

    def close(self):
        if self.stuck:
            raise sqlite3.OperationalError("disk I/O error")
        super().close()


class TestFailedRollback:
    """A ROLLBACK that fails leaves the shared connection inside the transaction. A sibling took that for nesting and
    its write was acknowledged, then never committed: visible on the shared connection, gone on reopen."""

    def test_a_write_after_a_rollback_that_failed_is_durable_or_raises(self, db_path):
        a, b = MemoryStore(db_path), MemoryStore(db_path)
        try:
            _fail_in_tx_and_lose_the_rollback(a, deny_rollback=True)
            try:
                b.add_fact(FACT)
            except sqlite3.Error:
                pass  # refused: nothing was promised
            else:
                assert _count(db_path) == 1, "add_fact returned a fact id, but a separate connection does not see the fact"
        finally:
            a.close()
            b.close()
        with MemoryStore(db_path) as again:
            assert again.count_facts() == _count(db_path)

    def test_the_handles_of_a_connection_whose_rollback_failed_fail_on_their_next_use(self, db_path):
        a, b = MemoryStore(db_path), MemoryStore(db_path)
        try:
            _fail_in_tx_and_lose_the_rollback(a, deny_rollback=True)
            for handle in (a, b):
                with pytest.raises(sqlite3.Error):
                    handle.add_fact(FACT)
                with pytest.raises(sqlite3.Error):
                    handle.count_facts()
            assert _count(db_path) == 0
        finally:
            a.close()
            b.close()

    def test_a_new_open_after_a_failed_rollback_gets_a_working_connection(self, db_path):
        a, b = MemoryStore(db_path), MemoryStore(db_path)
        stranded = a._conn
        try:
            _fail_in_tx_and_lose_the_rollback(a, deny_rollback=True)
            with MemoryStore(db_path) as fresh:
                assert fresh._conn is not stranded
                assert fresh._conn.in_transaction is False
                fresh.add_fact(FACT)
                assert _count(db_path) == 1
        finally:
            a.close()
            b.close()
        assert MemoryStore._shared == {}
        with MemoryStore(db_path) as again:
            assert again.count_facts() == 1

    def test_a_rollback_that_works_leaves_the_siblings_alone(self, db_path):
        a, b = MemoryStore(db_path), MemoryStore(db_path)
        try:
            shared = a._conn
            _fail_in_tx_and_lose_the_rollback(a, deny_rollback=False)
            assert a._conn.in_transaction is False
            assert a._conn is b._conn is shared
            b.add_fact(FACT)
            assert a.count_facts() == 1
            assert _count(db_path) == 1
        finally:
            a.close()
            b.close()
        with MemoryStore(db_path) as again:
            assert again.count_facts() == 1

    def test_nested_transactions_still_join_the_outer_one(self, db_path):
        with MemoryStore(db_path) as store:
            with store._tx():
                with store._tx():
                    store.add_fact(FACT)
                assert store._conn.in_transaction is True
                assert _count(db_path) == 0  # not committed before the outer one ends
            assert _count(db_path) == 1
            with pytest.raises(ValueError, match="inner failed"):
                with store._tx():
                    store.add_fact("A second fact.")
                    with store._tx():
                        raise ValueError("inner failed")
            assert store.count_facts() == 1  # the whole outer transaction went, and the connection is still good
            store.add_fact("A third fact.")
            assert _count(db_path) == 2

    def test_a_connection_that_cannot_be_closed_after_a_failed_rollback_is_not_used_again(self, db_path, monkeypatch):
        real_connect = sqlite3.connect
        with monkeypatch.context() as opening:
            opening.setattr(sqlite3, "connect", lambda *a, **kw: real_connect(*a, factory=_StuckConnection, **kw))
            a, b = MemoryStore(db_path), MemoryStore(db_path)
        conn = a._conn
        try:
            conn.stuck = True
            _fail_in_tx_and_lose_the_rollback(a, deny_rollback=True)
            assert conn.in_transaction is True  # still open, still inside the transaction
            for handle in (a, b):
                with pytest.raises(sqlite3.Error):
                    handle.count_facts()
                with pytest.raises(sqlite3.Error):
                    handle.add_fact(FACT)
            assert _count(db_path) == 0
        finally:
            conn.stuck = False
            a.close()
            b.close()


def _double_fault_then_close_the_first(db_path, monkeypatch):
    """Two handles; a transaction fails, its ROLLBACK is denied and the close of the connection fails too (both
    handles are quarantined, the connection stays open inside the transaction); then the NON-last handle is closed
    and SQLite lets statements through again. Returns (closed handle, sibling, raw connection)."""
    real_connect = sqlite3.connect
    with monkeypatch.context() as opening:
        opening.setattr(sqlite3, "connect", lambda *a, **kw: real_connect(*a, factory=_StuckConnection, **kw))
        a, b = MemoryStore(db_path), MemoryStore(db_path)
    a.add_fact(FACT)
    raw = a._conn
    raw.stuck = True
    _fail_in_tx_and_lose_the_rollback(a, deny_rollback=True)
    assert a.quarantined and b.quarantined
    a.close()
    raw.set_authorizer(None)
    assert raw.in_transaction is True
    return a, b, raw


def _what_a_separate_connection_sees(path) -> tuple:
    other = sqlite3.connect(str(path))
    try:
        return tuple(other.execute("SELECT helpful_count, (SELECT COUNT(*) FROM fact_embeddings) FROM facts "
                                   "WHERE fact_id = 1").fetchone())
    finally:
        other.close()


class TestReleasedHandleOfAQuarantinedConnection:
    """Releasing a handle cleared its entry, and with it the only thing that said the connection was given up: the
    closed handle got the raw connection back, still inside the stranded transaction, and acknowledged writes that
    were never committed."""

    @pytest.mark.parametrize("write", [
        pytest.param(lambda handle: handle.record_feedback(1, True), id="record_feedback"),
        pytest.param(lambda handle: handle.put_vectors("test", [(1, text_hash(FACT), b"1234")]), id="put_vectors"),
    ])
    def test_a_handle_closed_after_the_double_fault_acknowledges_nothing(self, db_path, monkeypatch, write):
        closed, sibling, raw = _double_fault_then_close_the_first(db_path, monkeypatch)
        try:
            with pytest.raises(sqlite3.Error):
                write(closed)
            assert _what_a_separate_connection_sees(db_path) == (0, 0)
        finally:
            raw.stuck = False
            sibling.close()

    def test_a_handle_closed_before_the_double_fault_acknowledges_nothing_either(self, db_path, monkeypatch):
        real_connect = sqlite3.connect
        with monkeypatch.context() as opening:
            opening.setattr(sqlite3, "connect", lambda *a, **kw: real_connect(*a, factory=_StuckConnection, **kw))
            closed, other = MemoryStore(db_path), MemoryStore(db_path)
        closed.add_fact(FACT)
        closed.close()  # healthy: the connection goes on with the other handle
        raw = other._conn
        raw.stuck = True
        try:
            _fail_in_tx_and_lose_the_rollback(other, deny_rollback=True)
            raw.set_authorizer(None)
            with pytest.raises(sqlite3.Error):
                closed.record_feedback(1, True)
            assert _what_a_separate_connection_sees(db_path) == (0, 0)
        finally:
            raw.stuck = False
            other.close()

    def test_the_sibling_is_still_quarantined_and_the_closed_handle_says_so(self, db_path, monkeypatch):
        closed, sibling, raw = _double_fault_then_close_the_first(db_path, monkeypatch)
        try:
            assert closed.quarantined is True and sibling.quarantined is True
            with pytest.raises(sqlite3.ProgrammingError):
                sibling.count_facts()
            with pytest.raises(sqlite3.ProgrammingError):
                closed.count_facts()
        finally:
            raw.stuck = False
            sibling.close()
            closed.close()  # twice: nothing more happens

    def test_the_stores_that_open_a_connection_of_their_own_still_construct(self, db_path):
        from holomem.bridge.endpoint import _reader
        from holomem.engine.memory_map import _ReadOnlyStore
        from holomem.export import _journal_reader

        with MemoryStore(db_path) as store:
            store.add_fact(FACT)
        reader = _reader(db_path)
        try:
            assert reader.count_facts() == 1 and reader.quarantined is False
        finally:
            reader.close()
        snapshot = _ReadOnlyStore(db_path)
        try:
            assert snapshot.count_facts() == 1 and snapshot.quarantined is False
        finally:
            snapshot.close()
            snapshot.close()
        conn = sqlite3.connect(str(db_path))
        try:
            assert _journal_reader(conn)._conn is conn
        finally:
            conn.close()


def _handles_closed_first_then_fault_on_it(db_path, monkeypatch, count, *, stuck):
    """*count* handles on a store that holds one fact; the first is closed (non-last), then a transaction fails ON THAT
    CLOSED HANDLE and its ROLLBACK is denied (with *stuck*, the close of the connection fails too: it stays open
    inside the transaction). Returns (handles, raw connection, what a separate connection saw before)."""
    with MemoryStore(db_path) as seed:
        seed.add_fact(FACT)
    real_connect = sqlite3.connect
    with monkeypatch.context() as opening:
        opening.setattr(sqlite3, "connect", lambda *a, **kw: real_connect(*a, factory=_StuckConnection, **kw))
        handles = [MemoryStore(db_path) for _ in range(count)]
    raw = handles[0]._conn
    raw.stuck = stuck
    handles[0].close()
    _fail_in_tx_and_lose_the_rollback(handles[0], deny_rollback=True)
    return handles, raw, _dump(db_path)


def _dump(path) -> list:
    other = sqlite3.connect(str(path))
    try:
        return list(other.iterdump())
    finally:
        other.close()


_SIBLING_WRITES = [
    pytest.param(lambda handle: handle.add_fact("The bank is open on Thursdays."), id="add_fact"),
    pytest.param(lambda handle: handle.end_fact(1), id="end_fact"),
    pytest.param(lambda handle: handle.forget_fact(1), id="forget_fact"),
]


class TestFaultOnAHandleThatWasClosed:
    """A closed handle (not the last) still reaches the shared connection. When ITS transaction failed and its
    ROLLBACK was denied, _quarantine wrote to the entry through `_entry`, which close() had cleared: nothing was
    marked or closed, the body's exception was replaced by a TypeError, and the sibling wrote into the stranded
    transaction and was acknowledged."""

    @pytest.mark.parametrize("write", _SIBLING_WRITES)
    @pytest.mark.parametrize("count", [2, 3])
    def test_the_sibling_does_not_acknowledge_a_write_into_the_stranded_transaction(self, db_path, monkeypatch,
                                                                                      count, write):
        handles, raw, before = _handles_closed_first_then_fault_on_it(db_path, monkeypatch, count, stuck=True)
        try:
            raw.set_authorizer(None)
            assert raw.in_transaction is True  # the stranded transaction: the connection could not be closed
            assert all(handle.quarantined for handle in handles)
            with pytest.raises(sqlite3.Error):
                write(handles[-1])
            assert _dump(db_path) == before
        finally:
            raw.stuck = False
            for handle in handles:
                handle.close()

    def test_a_fresh_open_after_the_fault_on_a_closed_handle_works(self, db_path, monkeypatch):
        handles, raw, before = _handles_closed_first_then_fault_on_it(db_path, monkeypatch, 2, stuck=False)
        try:
            assert all(handle.quarantined for handle in handles)
            with pytest.raises(sqlite3.Error):
                handles[-1].add_fact("The bank is open on Thursdays.")
            assert _dump(db_path) == before
            with MemoryStore(db_path) as fresh:
                assert fresh._conn is not raw and fresh.quarantined is False
                fresh.add_fact("The cider press runs on Fridays.")
            assert _count(db_path) == 2
        finally:
            for handle in handles:
                handle.close()
