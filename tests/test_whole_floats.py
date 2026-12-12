"""Whole numbers sent as floats: an MCP host may pass `3` as `3.0`.

Antigravity reportedly hands tool arguments to the server through a protobuf Struct, where every number is a double,
so a version id the agent copied from memory_history as 3 arrives as 3.0 (documented by Agents' Memory Ledger,
docs/AGENT-ADAPTERS.md, which converts them back in its own MCP adapter). The person's precondition must still hold:
an `expect` with the version they saw writes, a stale one is refused with changed_since, a merge's `from` ids are the
facts named, and an outcome's correction references are recorded — not a refusal of the argument's shape that leaves
the agent unable to write safely at all.

The refusal tests for `expect` and `from` are guards that also pass on the code before the whole-float fix: a number
that is not whole, or too large for a double to name one integer, is still not an id. A `fact_id` like that went
through int() and named fact #1 (memory_forget deleted it); the fact_id tests at the end hold that it no longer does."""
from __future__ import annotations

from pathlib import Path

import pytest

from test_expect import add, head, moved_on, store_row
from test_experience import ASK, DEPLOY, EXP, attempt_of, outcome, rows
from test_hooks import context, hook, prompt, seed
from test_mcp_server import Client


@pytest.fixture
def home(tmp_path) -> Path:
    return tmp_path / "holo"


@pytest.fixture
def mcp(home):
    client = Client(home).start()
    yield client
    client.close()


def test_expect_with_the_seen_version_as_a_float_writes(mcp, home):
    fact_id = add(mcp, "Lena lives in Lisbon")
    seen = head(mcp, fact_id)
    answer, is_error = mcp.call("memory_change", fact_id=fact_id, content="Lena lives in Porto",
                                valid_from="2026-02-01", expect={str(fact_id): float(seen)})
    assert not is_error, answer
    assert store_row(home, fact_id)[0] == "Lena lives in Porto"


def test_expect_with_a_stale_version_as_a_float_answers_changed_since(mcp, home):
    fact_id, seen, now = moved_on(mcp, "Lena lives in Lisbon")
    answer, is_error = mcp.call("memory_end", fact_id=fact_id, valid_to="2026-03-01",
                                expect={str(fact_id): float(seen)})
    assert is_error and answer.get("changed_since") == {str(fact_id): now}, answer
    assert store_row(home, fact_id)[0] == "Lena lives in Lisbon again"


@pytest.mark.parametrize("as_list", [True, False])
def test_merge_takes_its_from_ids_as_floats(mcp, as_list):
    keep, copy = add(mcp, "Lena lives in Lisbon"), add(mcp, "Lena's home is in Lisbon")
    given = [float(copy)] if as_list else float(copy)
    answer, is_error = mcp.call("memory_merge", fact_id=keep, **{"from": given}, expect={str(copy): head(mcp, copy)})
    assert not is_error and answer["merged"] == [copy], answer
    search, _ = mcp.call("memory_search", query="Lena Lisbon")
    assert [r["fact_id"] for r in search["results"]] == [keep], search


def test_an_outcome_records_its_correction_references_given_as_floats(home):
    (fid,) = seed(home, [(DEPLOY, [])], EXP)
    attempt = attempt_of(context(hook(home, "user-prompt", prompt(ASK))))
    (version,), = rows(home / "memory_store.db", "SELECT version_id FROM fact_versions WHERE fact_id = ? AND "
                                                 "status = 'current'", (fid,))
    client = Client(home).start()
    try:
        done, is_error = outcome(client, attempt,
                                 correction_refs=[{"fact_id": float(fid), "version_id": float(version)}])
        assert not is_error and done["recorded"] is True, done
    finally:
        client.close()
    assert rows(home / "memory_store.db", "SELECT fact_id, version_id FROM memory_attempt_refs WHERE attempt_id = ?",
                (attempt,)) == [(fid, version)]


@pytest.mark.parametrize("version", [1.5, float("inf")])
def test_a_number_that_is_not_whole_is_still_refused(mcp, home, version):
    fact_id = add(mcp, "Lena lives in Lisbon")
    answer, is_error = mcp.call("memory_end", fact_id=fact_id, valid_to="2026-03-01",
                                expect={str(fact_id): version})
    assert is_error and "expect" in answer["error"], answer
    assert store_row(home, fact_id)[0] == "Lena lives in Lisbon"


def test_a_float_too_large_to_name_one_id_is_refused_as_an_id(mcp):
    keep = add(mcp, "Lena lives in Lisbon")
    answer, is_error = mcp.call("memory_merge", fact_id=keep, **{"from": [1e20]})
    assert is_error and "'from'" in answer["error"], answer


@pytest.mark.parametrize("given", [1.7, True, 1e20, 10 ** 30, "0_1", "١"])
def test_a_fact_id_that_is_not_one_integer_names_no_fact(mcp, home, given):
    """`fact_id: 1.7`, `true`, "0_1" or "١" (an Arabic-Indic one) went through int() and acted on fact #1 —
    memory_forget included, so a malformed id deleted a fact nobody named; 1e20 and 10**30 failed with SQLite's
    OverflowError. They are refused now, and the fact stays."""
    fact_id = add(mcp, "Lena lives in Lisbon")
    assert fact_id == 1
    answer, is_error = mcp.call("memory_forget", fact_id=given)
    assert is_error and "fact_id must be an integer" in answer["error"], answer
    assert store_row(home, fact_id)[0] == "Lena lives in Lisbon"


@pytest.mark.parametrize("form", [float, str, lambda i: f" {i} "])
def test_a_fact_id_sent_as_a_whole_float_or_digits_is_the_fact(mcp, home, form):
    """Guards: 3.0 (made an int at the entry) and a string of the digits 0-9, as models send it, still name the fact."""
    fact_id = add(mcp, "Lena lives in Lisbon")
    answer, is_error = mcp.call("memory_forget", fact_id=form(fact_id))
    assert not is_error, answer
    assert store_row(home, fact_id) is None
