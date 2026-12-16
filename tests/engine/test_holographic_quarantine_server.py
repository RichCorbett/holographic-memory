"""0.17.x: a memory server whose store lost a rollback does not stay dead.

The shared connection of a store whose ROLLBACK failed is closed and refused (MemoryStore._quarantine); the server
holds one store for the whole session, so until it opened a new one every later tool call failed. It drops what it
holds when the store says it is quarantined, and the next call opens a new connection.
"""
from __future__ import annotations

import sqlite3

from holomem.engine.store import MemoryStore


def _facts(path) -> list[str]:
    """The facts as a separate, new connection sees them: what the next process would find."""
    other = sqlite3.connect(str(path))
    try:
        return [row[0] for row in other.execute("SELECT content FROM facts ORDER BY fact_id")]
    finally:
        other.close()


def test_the_call_after_a_lost_rollback_opens_a_new_connection_and_nothing_acknowledged_is_lost(
        holomem_server, tmp_path, monkeypatch):
    home = tmp_path / "holo"
    server = holomem_server(home)
    first, error = server.call("memory_add", content="The berry farm opens on Saturdays.")
    assert not error and first["status"] == "added"

    conn = server.store._conn
    conn.set_authorizer(lambda op, name, *_: sqlite3.SQLITE_DENY
                        if op == sqlite3.SQLITE_TRANSACTION and name == "ROLLBACK" else sqlite3.SQLITE_OK)
    with monkeypatch.context() as failing:
        failing.setattr(MemoryStore, "_invalidate_bank",
                        lambda self, category: (_ for _ in ()).throw(RuntimeError("the disk failed")))
        answer, error = server.call("memory_add", content="The cider press is broken.")
    assert error and "the disk failed" in answer["error"]  # the call that hit it says so: nothing is retried
    assert server.store.quarantined

    answer, error = server.call("memory_stats")  # the next call: a new connection
    assert not error and answer["facts"] == 1
    assert server.store._conn is not conn
    added, error = server.call("memory_add", content="The jam shop closes at noon.")
    assert not error and added["status"] == "added"
    assert _facts(home / "memory_store.db") == ["The berry farm opens on Saturdays.", "The jam shop closes at noon."]


def test_a_failed_call_on_a_healthy_store_keeps_what_the_server_holds(holomem_server, tmp_path, monkeypatch):
    server = holomem_server(tmp_path / "holo")
    server.call("memory_add", content="The berry farm opens on Saturdays.")
    store, tools = server.store, server.server.tools
    with monkeypatch.context() as failing:
        failing.setattr(MemoryStore, "_invalidate_bank",
                        lambda self, category: (_ for _ in ()).throw(RuntimeError("boom")))
        _, error = server.call("memory_add", content="The cider press is broken.")
    assert error
    assert not store.quarantined
    assert server.store is store and server.server.tools is tools  # the rollback worked: nothing was reopened
    assert server.call("memory_stats")[0]["facts"] == 1
