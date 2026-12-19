"""Regression tests for Audit 3.5: MemoryStore._check_vectors() must select stale rows inside _tx()."""
from __future__ import annotations

import sqlite3

from holomem.engine.store import MemoryStore


def test_check_vectors_does_not_overwrite_concurrent_edit_with_stale_vector(tmp_path, monkeypatch):
    """A3.5: if another writer updates a fact and its vector between the pre-check and _tx(), _check_vectors() must
    not overwrite the new vector with one computed from pre-transaction text."""
    db = tmp_path / "memory_store.db"
    hrr_dim = 64
    store = MemoryStore(db, hrr_dim=hrr_dim)
    try:
        fid, _ = store.add_fact_status("Old claim about Mars orbit.")
        store._conn.execute("UPDATE facts SET hrr_vector = NULL WHERE fact_id = ?", (fid,))

        sentinel = b"HRR1" + b"\xab" * (4 * hrr_dim)
        real_tx = MemoryStore._tx
        raced = False

        def _race_before_tx(self):
            nonlocal raced
            if not raced:
                raced = True
                other = sqlite3.connect(db, isolation_level=None)
                try:
                    other.execute(
                        "UPDATE facts SET content = ?, hrr_vector = ? WHERE fact_id = ?",
                        ("New claim about Venus atmosphere.", sentinel, fid),
                    )
                finally:
                    other.close()
            return real_tx(self)

        monkeypatch.setattr(MemoryStore, "_tx", _race_before_tx)
        store._check_vectors()

        assert raced is True
        stored = bytes(store._one("SELECT hrr_vector FROM facts WHERE fact_id = ?", (fid,))[0])
        assert stored == sentinel
    finally:
        store.close()


def test_check_vectors_encodes_updated_text_when_concurrent_edit_leaves_vector_null(tmp_path, monkeypatch):
    """A3.5: if another writer changes content while leaving hrr_vector NULL before _tx(), _check_vectors() must
    encode the current post-edit text, not the stale pre-transaction text."""
    db = tmp_path / "memory_store.db"
    hrr_dim = 64
    store = MemoryStore(db, hrr_dim=hrr_dim)
    try:
        old_text = "Old claim about Mars orbit."
        new_text = "New claim about Venus atmosphere."
        fid, _ = store.add_fact_status(old_text)
        ref_new, _ = store.add_fact_status(new_text)
        expected_new_vec = bytes(store._one("SELECT hrr_vector FROM facts WHERE fact_id = ?", (ref_new,))[0])
        old_vec = bytes(store._one("SELECT hrr_vector FROM facts WHERE fact_id = ?", (fid,))[0])
        assert expected_new_vec != old_vec

        store._conn.execute("DELETE FROM facts WHERE fact_id = ?", (ref_new,))
        store._conn.execute("UPDATE facts SET hrr_vector = NULL WHERE fact_id = ?", (fid,))

        real_tx = MemoryStore._tx
        raced = False

        def _race_before_tx(self):
            nonlocal raced
            if not raced:
                raced = True
                other = sqlite3.connect(db, isolation_level=None)
                try:
                    other.execute(
                        "UPDATE facts SET content = ?, hrr_vector = NULL WHERE fact_id = ?",
                        (new_text, fid),
                    )
                finally:
                    other.close()
            return real_tx(self)

        monkeypatch.setattr(MemoryStore, "_tx", _race_before_tx)
        store._check_vectors()

        assert raced is True
        stored = bytes(store._one("SELECT hrr_vector FROM facts WHERE fact_id = ?", (fid,))[0])
        assert stored == expected_new_vec
    finally:
        store.close()


def test_check_vectors_fast_path_takes_no_write_lock_when_all_vectors_current(tmp_path):
    """Already-indexed stores must return from the read-only LIMIT 1 probe without starting BEGIN IMMEDIATE."""
    db = tmp_path / "memory_store.db"
    store = MemoryStore(db, hrr_dim=64)
    try:
        store.add_fact_status("All vectors are current here.")
        seen_sql: list[str] = []
        store._conn.set_trace_callback(seen_sql.append)
        store._check_vectors()
        store._conn.set_trace_callback(None)
        assert not any("BEGIN IMMEDIATE" in s for s in seen_sql)
    finally:
        store.close()
