"""Regression tests for Audit 1.5: drifted legacy edits must not inherit prior confirmations on reopen."""
from __future__ import annotations

import sqlite3

from holomem.engine.store import MemoryStore


def test_drifted_legacy_edit_drops_prior_confirmations_on_reopen(tmp_path):
    """A1.5: a raw SQL / pre-0.15 content update reconciled by _reconcile_history() must clear fact_confirmations,
    while an unchanged reopen retains them."""
    db = tmp_path / "memory_store.db"
    store = MemoryStore(db, hrr_dim=64)
    try:
        fid, _ = store.add_fact_status("The weekly sync is on Saturday.", source={"origin": "inferred"})
        res = store.record_confirmation(fid, {"session_id": "s1", "via": "mcp"})
        assert res["confirmed"] is True
        assert store.origins([fid])[fid] == {"origin": "confirmed", "confirmations": 1}
    finally:
        store.close()

    # Unchanged reopen retains the confirmation.
    store = MemoryStore(db, hrr_dim=64)
    try:
        assert store.origins([fid])[fid] == {"origin": "confirmed", "confirmations": 1}
    finally:
        store.close()

    # Simulate an older binary updating facts.content directly without recording a new version.
    conn = sqlite3.connect(db, isolation_level=None)
    try:
        conn.execute("UPDATE facts SET content = ? WHERE fact_id = ?", ("The weekly sync is on Tuesday.", fid))
    finally:
        conn.close()

    store = MemoryStore(db, hrr_dim=64)
    try:
        assert store.origins([fid])[fid] == {"origin": None, "confirmations": 0}
        assert store._one("SELECT COUNT(*) FROM fact_confirmations WHERE fact_id = ?", (fid,))[0] == 0
        versions = store.history(fid)["versions"]
        assert [v["status"] for v in versions] == ["changed", "current"]
        assert versions[-1]["content"] == "The weekly sync is on Tuesday."
    finally:
        store.close()


def test_drifted_legacy_edit_drops_only_drifted_fact_confirmations(tmp_path):
    """A1.5: clearing confirmations on a drifted fact must not touch confirmations of other unchanged facts."""
    db = tmp_path / "memory_store.db"
    store = MemoryStore(db, hrr_dim=64)
    try:
        f_drifted, _ = store.add_fact_status("Deployment runs on Saturday.", source={"origin": "inferred"})
        f_kept, _ = store.add_fact_status("Backups run at midnight.", source={"origin": "inferred"})
        store.record_confirmation(f_drifted, {"session_id": "s1", "via": "mcp"})
        store.record_confirmation(f_kept, {"session_id": "s1", "via": "mcp"})
    finally:
        store.close()

    conn = sqlite3.connect(db, isolation_level=None)
    try:
        conn.execute("UPDATE facts SET content = ? WHERE fact_id = ?", ("Deployment runs on Tuesday.", f_drifted))
    finally:
        conn.close()

    store = MemoryStore(db, hrr_dim=64)
    try:
        origins = store.origins([f_drifted, f_kept])
        assert origins[f_drifted] == {"origin": None, "confirmations": 0}
        assert origins[f_kept] == {"origin": "confirmed", "confirmations": 1}
    finally:
        store.close()
