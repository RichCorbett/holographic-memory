"""Preflight version checks: a too-new store is refused before any journal change, DDL, or write."""

import sqlite3
import subprocess
import sys

import pytest

from holomem.engine.history import HistoryTooNew, StoreTooNew
from holomem.engine.store import MemoryStore


def _seed(tmp_path):
    db = tmp_path / "memory_store.db"
    s = MemoryStore(db, hrr_dim=64)
    s.add_fact("The billing service deploys to staging with systemd.")
    s.close()
    return db


def _raw(db):
    conn = sqlite3.connect(db, isolation_level=None)
    conn.row_factory = sqlite3.Row
    return conn


def _tables(conn) -> set[str]:
    return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}


@pytest.mark.parametrize("marker,exc_type", [("schema_version", StoreTooNew), ("history_schema", HistoryTooNew)])
def test_too_new_store_refused_without_modifying_store(tmp_path, marker, exc_type):
    db = _seed(tmp_path)
    conn = _raw(db)
    try:
        conn.execute("PRAGMA journal_mode = DELETE")
        conn.execute("DROP TABLE entity_aliases")
        conn.execute("UPDATE meta SET value = '99' WHERE key = ?", (marker,))
        if marker == "history_schema":
            conn.execute("UPDATE meta SET value = '1' WHERE key = 'schema_version'")
        before_mode = str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
    finally:
        conn.close()

    with pytest.raises(exc_type):
        MemoryStore(db, hrr_dim=64)
    with pytest.raises(exc_type):
        MemoryStore(db, hrr_dim=64, migrate=False)

    check = _raw(db)
    try:
        assert "entity_aliases" not in _tables(check)
        assert check.execute("SELECT value FROM meta WHERE key = ?", (marker,)).fetchone()[0] == "99"
        assert str(check.execute("PRAGMA journal_mode").fetchone()[0]).lower() == before_mode == "delete"
    finally:
        check.close()


def test_history_schema_too_new_does_not_recreate_dropped_table_or_stamp_schema(tmp_path):
    db = _seed(tmp_path)
    conn = _raw(db)
    try:
        conn.execute("PRAGMA journal_mode = DELETE")
        conn.execute("DROP TABLE fact_embeddings")
        conn.execute("DROP TABLE entity_tombstones")
        conn.execute("UPDATE meta SET value = '99' WHERE key = 'history_schema'")
        conn.execute("UPDATE meta SET value = '1' WHERE key = 'schema_version'")
    finally:
        conn.close()

    with pytest.raises(HistoryTooNew):
        MemoryStore(db, hrr_dim=64)

    check = _raw(db)
    try:
        tables = _tables(check)
        assert "fact_embeddings" not in tables
        assert "entity_tombstones" not in tables
        assert check.execute("SELECT value FROM meta WHERE key = 'history_schema'").fetchone()[0] == "99"
        assert check.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()[0] == "1"
        assert str(check.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "delete"
    finally:
        check.close()


@pytest.mark.parametrize("marker,exc_type", [("schema_version", StoreTooNew), ("history_schema", HistoryTooNew)])
def test_race_at_init_db_entry_leaves_journal_mode_and_ddl_untouched(tmp_path, marker, exc_type):
    db = _seed(tmp_path)
    conn = _raw(db)
    try:
        conn.execute("PRAGMA journal_mode = DELETE")
        conn.execute("DROP TABLE entity_aliases")
    finally:
        conn.close()

    class RacingStore(MemoryStore):
        def _init_db(self) -> None:
            racer = _raw(db)
            try:
                racer.execute("UPDATE meta SET value = '99' WHERE key = ?", (marker,))
            finally:
                racer.close()
            super()._init_db()

    with pytest.raises(exc_type):
        RacingStore(db, hrr_dim=64)

    check = _raw(db)
    try:
        assert str(check.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "delete"
        assert "entity_aliases" not in _tables(check)
        assert check.execute("SELECT value FROM meta WHERE key = ?", (marker,)).fetchone()[0] == "99"
    finally:
        check.close()


def test_race_at_migrate_entry_leaves_tables_and_markers_untouched(tmp_path):
    db = _seed(tmp_path)
    conn = _raw(db)
    try:
        conn.execute("PRAGMA journal_mode = DELETE")
        conn.execute("DROP TABLE fact_embeddings")
        conn.execute("UPDATE meta SET value = '1' WHERE key = 'schema_version'")
    finally:
        conn.close()

    class RacingMigrateStore(MemoryStore):
        def _migrate(self) -> None:
            racer = _raw(db)
            try:
                racer.execute("UPDATE meta SET value = '99' WHERE key = 'history_schema'")
            finally:
                racer.close()
            super()._migrate()

    # Open migrate=False first so entry["ready"] is True while migrated stays False, reaching standalone _migrate().
    pre = MemoryStore(db, hrr_dim=64, migrate=False)
    try:
        with pytest.raises(HistoryTooNew):
            RacingMigrateStore(db, hrr_dim=64)
    finally:
        pre.close()

    check = _raw(db)
    try:
        assert "fact_embeddings" not in _tables(check)
        assert check.execute("SELECT value FROM meta WHERE key = 'history_schema'").fetchone()[0] == "99"
        assert check.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()[0] == "1"
    finally:
        check.close()


@pytest.mark.parametrize("marker,exc_type", [("schema_version", StoreTooNew), ("history_schema", HistoryTooNew)])
def test_warm_handle_writes_recheck_versions_under_writer_lock(tmp_path, marker, exc_type):
    db = _seed(tmp_path)
    writer = MemoryStore(db, hrr_dim=64)
    try:
        ext = _raw(db)
        try:
            ext.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('scrub_pending', 'm1')")
            ext.execute("UPDATE meta SET value = '99' WHERE key = ?", (marker,))
        finally:
            ext.close()

        with pytest.raises(exc_type):
            writer.add_fact("Should be refused after bump.")
        with pytest.raises(exc_type):
            writer.record_retrievals([1])
        with pytest.raises(exc_type):
            writer.add_retrieval_counts({1: 2})
        with pytest.raises(exc_type):
            writer.drop_orphan_confirmations()
        with pytest.raises(exc_type):
            writer.scrub()
    finally:
        writer.close()

    check = _raw(db)
    try:
        assert check.execute("SELECT COUNT(*) FROM facts").fetchone()[0] == 1
        assert check.execute("SELECT retrieval_count FROM facts WHERE fact_id = 1").fetchone()[0] == 0
        assert check.execute("SELECT value FROM meta WHERE key = 'scrub_pending'").fetchone()[0] == "m1"
    finally:
        check.close()


def test_crashed_wal_refusal_keeps_db_and_wal_sidecars_untouched(tmp_path):
    db = _seed(tmp_path)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import os, sqlite3, sys; "
            "c = sqlite3.connect(sys.argv[1], isolation_level=None); "
            "c.execute('PRAGMA journal_mode=WAL'); "
            "c.execute(\"UPDATE meta SET value='99' WHERE key='schema_version'\"); "
            "os._exit(0)",
            str(db),
        ],
        check=True,
    )
    wal = tmp_path / "memory_store.db-wal"
    shm = tmp_path / "memory_store.db-shm"
    assert wal.exists() and shm.exists() and wal.stat().st_size > 0
    before_db = db.read_bytes()
    before_wal = wal.read_bytes()

    with pytest.raises(StoreTooNew):
        MemoryStore(db, hrr_dim=64)

    assert wal.exists() and shm.exists()
    assert db.read_bytes() == before_db
    assert wal.read_bytes() == before_wal


def test_legacy_stores_without_version_markers_still_open(tmp_path):
    legacy = tmp_path / "legacy_nometa.db"
    conn = _raw(legacy)
    try:
        conn.executescript("""
            CREATE TABLE facts (
                fact_id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL UNIQUE,
                category TEXT DEFAULT 'general',
                tags TEXT DEFAULT '',
                trust_score REAL DEFAULT 0.5,
                retrieval_count INTEGER DEFAULT 0,
                helpful_count INTEGER DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE entities (
                entity_id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                entity_type TEXT DEFAULT 'unknown',
                aliases TEXT DEFAULT '',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE fact_entities (
                fact_id INTEGER,
                entity_id INTEGER,
                PRIMARY KEY (fact_id, entity_id)
            );
            CREATE VIRTUAL TABLE facts_fts USING fts5(content, tags, content=facts, content_rowid=fact_id);
            INSERT INTO facts (fact_id, content) VALUES (1, 'Legacy database without meta table.');
            INSERT INTO facts_fts (rowid, content, tags) VALUES (1, 'Legacy database without meta table.', '');
        """)
    finally:
        conn.close()

    store = MemoryStore(legacy, hrr_dim=64)
    try:
        assert store.count_facts() == 1
        assert store._meta("schema_version") == "2"
    finally:
        store.close()

    unmarked = _seed(tmp_path / "sub")
    c2 = _raw(unmarked)
    try:
        c2.execute("DELETE FROM meta WHERE key IN ('schema_version', 'history_schema')")
    finally:
        c2.close()
    s2 = MemoryStore(unmarked, hrr_dim=64)
    try:
        assert s2.count_facts() == 1
    finally:
        s2.close()


def test_bridge_probe_refuses_schema_version_too_new(tmp_path):
    from holomem.bridge.endpoint import _probe, _too_new

    db = _seed(tmp_path)
    conn = _raw(db)
    try:
        conn.execute("UPDATE meta SET value = '99' WHERE key = 'schema_version'")
    finally:
        conn.close()

    found = _probe(db, "p1")
    assert found is not None
    assert _too_new(found)


def test_migrate_false_opens_initialized_store_under_write_lock(tmp_path):
    db = _seed(tmp_path)
    holder = _raw(db)
    holder.execute("BEGIN IMMEDIATE")
    try:
        store = MemoryStore(db, hrr_dim=64, migrate=False)
        try:
            assert store.count_facts() == 1
        finally:
            store.close()
    finally:
        holder.execute("ROLLBACK")
        holder.close()


def test_race_at_init_db_entry_when_schema_current_refuses_wal_promotion(tmp_path, monkeypatch):
    db = _seed(tmp_path)
    conn = _raw(db)
    try:
        conn.execute("PRAGMA journal_mode = DELETE")
    finally:
        conn.close()

    real_init_db = MemoryStore._init_db

    def _bump_then_init(self):
        racer = _raw(db)
        try:
            racer.execute("UPDATE meta SET value = '99' WHERE key = 'schema_version'")
        finally:
            racer.close()
        return real_init_db(self)

    monkeypatch.setattr(MemoryStore, "_init_db", _bump_then_init)

    with pytest.raises(StoreTooNew):
        MemoryStore(db, hrr_dim=64)

    check = _raw(db)
    try:
        assert str(check.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "delete"
    finally:
        check.close()


def test_race_at_wal_promotion_fast_path_leaves_delete_mode(tmp_path, monkeypatch):
    import holomem.engine.store as store_mod

    db = _seed(tmp_path)
    conn = _raw(db)
    try:
        conn.execute("PRAGMA journal_mode = DELETE")
    finally:
        conn.close()

    real_wal = store_mod.apply_wal_with_fallback

    def _bump_before_wal(conn_arg, **kwargs):
        racer = _raw(db)
        try:
            racer.execute("UPDATE meta SET value = '99' WHERE key = 'schema_version'")
        finally:
            racer.close()
        return real_wal(conn_arg, **kwargs)

    monkeypatch.setattr(store_mod, "apply_wal_with_fallback", _bump_before_wal)

    with pytest.raises(StoreTooNew):
        MemoryStore(db, hrr_dim=64)

    check = _raw(db)
    try:
        assert str(check.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "delete"
    finally:
        check.close()


def test_race_at_wal_promotion_with_missing_index_leaves_index_absent_and_delete_mode(tmp_path, monkeypatch):
    import holomem.engine.store as store_mod

    db = _seed(tmp_path)
    conn = _raw(db)
    try:
        conn.execute("PRAGMA journal_mode = DELETE")
        conn.execute("DROP INDEX idx_facts_trust")
    finally:
        conn.close()

    real_wal = store_mod.apply_wal_with_fallback

    def _bump_before_wal(conn_arg, **kwargs):
        racer = _raw(db)
        try:
            racer.execute("UPDATE meta SET value = '99' WHERE key = 'schema_version'")
        finally:
            racer.close()
        return real_wal(conn_arg, **kwargs)

    monkeypatch.setattr(store_mod, "apply_wal_with_fallback", _bump_before_wal)

    with pytest.raises(StoreTooNew):
        MemoryStore(db, hrr_dim=64)

    check = _raw(db)
    try:
        assert str(check.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "delete"
        assert check.execute("SELECT COUNT(*) FROM sqlite_master WHERE name = 'idx_facts_trust'").fetchone()[0] == 0
    finally:
        check.close()


def test_scrub_race_after_entry_check_refuses_before_vacuum(tmp_path, monkeypatch):
    db = _seed(tmp_path)
    wal = tmp_path / "memory_store.db-wal"
    store = MemoryStore(db, hrr_dim=64)
    try:
        writer = _raw(db)
        try:
            writer.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('scrub_pending', 'm1')")
        finally:
            writer.close()

        real_check = MemoryStore._check_versions
        calls = 0
        mid = {}

        def _bump_after_first_check(self):
            nonlocal calls
            calls += 1
            real_check(self)
            if calls == 1:
                racer = _raw(db)
                try:
                    racer.execute("UPDATE meta SET value = '99' WHERE key = 'schema_version'")
                finally:
                    racer.close()
                mid["db"] = db.read_bytes()
                mid["wal"] = wal.read_bytes() if wal.exists() else b""

        monkeypatch.setattr(MemoryStore, "_check_versions", _bump_after_first_check)

        with pytest.raises(StoreTooNew):
            store.scrub()

        assert calls == 2
        assert db.read_bytes() == mid["db"]
        assert (wal.read_bytes() if wal.exists() else b"") == mid["wal"]
    finally:
        store.close()

    ro = sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        assert ro.execute("SELECT value FROM meta WHERE key = 'scrub_pending'").fetchone()[0] == "m1"
    finally:
        ro.close()


def test_migrate_true_repairs_index_dropped_after_init_ready(tmp_path, monkeypatch):
    db = _seed(tmp_path)
    real_ready = MemoryStore._init_ready

    def _drop_after_ready(self):
        ok = real_ready(self)
        if ok:
            racer = _raw(db)
            try:
                racer.execute("DROP INDEX IF EXISTS idx_facts_trust")
            finally:
                racer.close()
        return ok

    monkeypatch.setattr(MemoryStore, "_init_ready", _drop_after_ready)

    store = MemoryStore(db, hrr_dim=64)
    try:
        assert store.count_facts() == 1
    finally:
        store.close()

    check = _raw(db)
    try:
        assert check.execute("SELECT COUNT(*) FROM sqlite_master WHERE name = 'idx_facts_trust'").fetchone()[0] == 1
    finally:
        check.close()


def test_scrub_clear_holds_write_tx_across_version_check_and_refuses_too_new(tmp_path, monkeypatch):
    # Case 1: during the post-VACUUM version check, a write transaction is already open so no external writer can
    # commit a schema bump between _check_versions() and DELETE FROM meta WHERE key = 'scrub_pending'.
    db1 = _seed(tmp_path / "lock_check")
    s1 = MemoryStore(db1, hrr_dim=64)
    try:
        writer = _raw(db1)
        try:
            writer.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('scrub_pending', 'm1')")
        finally:
            writer.close()

        real_check = MemoryStore._check_versions
        calls = 0
        saw_in_tx = False
        racer_blocked = False

        def _probe_on_third_check(self):
            nonlocal calls, saw_in_tx, racer_blocked
            calls += 1
            real_check(self)
            if calls == 3:
                saw_in_tx = bool(self._conn.in_transaction)
                racer = sqlite3.connect(str(db1), isolation_level=None, timeout=0.0)
                try:
                    try:
                        racer.execute("UPDATE meta SET value = '99' WHERE key = 'schema_version'")
                    except sqlite3.OperationalError:
                        racer_blocked = True
                finally:
                    racer.close()

        monkeypatch.setattr(MemoryStore, "_check_versions", _probe_on_third_check)
        assert s1.scrub() is True
        assert calls == 3
        assert saw_in_tx is True
        assert racer_blocked is True
    finally:
        s1.close()

    # Case 2: a version bump committed right before _tx() clears scrub_pending raises StoreTooNew and leaves the mark.
    db2 = _seed(tmp_path / "bump_before_clear")
    s2 = MemoryStore(db2, hrr_dim=64)
    try:
        writer = _raw(db2)
        try:
            writer.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('scrub_pending', 'm2')")
        finally:
            writer.close()

        real_tx = MemoryStore._tx

        def _bump_before_tx(self):
            racer = _raw(db2)
            try:
                racer.execute("UPDATE meta SET value = '99' WHERE key = 'schema_version'")
            finally:
                racer.close()
            return real_tx(self)

        monkeypatch.setattr(MemoryStore, "_tx", _bump_before_tx)
        with pytest.raises(StoreTooNew):
            s2.scrub()
    finally:
        s2.close()

    ro = sqlite3.connect(db2.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        assert ro.execute("SELECT value FROM meta WHERE key = 'scrub_pending'").fetchone()[0] == "m2"
    finally:
        ro.close()
