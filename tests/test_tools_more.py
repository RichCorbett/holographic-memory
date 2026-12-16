"""The tools added after the first release: merge, keywords (update/enrich), names (entities/entity), reason, review.

Requirements:
- memory_merge: the facts in 'from' become part of fact_id; search then shows one fact; the merged text added again
  is answered "merged" and not stored as new; history of the kept fact lists what was merged; keywords of both are
  kept (the kept fact's first); 'from' that is not a list of integers is refused with nothing changed;
- memory_update gives a fact keywords: a word that is only a keyword then finds it; memory_enrich lists facts without
  keywords and stops listing one that has them; a new text is refused (that is change/correct);
- memory_entity alias: a fact stored about one name is found by probing the other; delete removes a name, not facts;
- memory_reason returns only the facts that involve every named entity;
- memory_review lists a near-duplicate and points to memory_merge; nothing is changed by it.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from test_mcp_server import Client


@pytest.fixture
def home(tmp_path) -> Path:
    return tmp_path / "holo"


@pytest.fixture
def mcp(home):
    client = Client(home).start()
    yield client
    client.close()


def call(mcp, tool: str, arguments: dict) -> tuple[dict, bool]:
    """Client.call with arguments that may be named 'name' (its own first parameter)."""
    import json

    result = mcp.request("tools/call", {"name": tool, "arguments": arguments})["result"]
    return json.loads(result["content"][0]["text"]), result["isError"]


def add(mcp, content: str, **extra) -> int:
    answer, is_error = mcp.call("memory_add", content=content, origin="said", **extra)
    assert not is_error and answer["status"] == "added", answer
    return answer["fact_id"]


def test_merge_keeps_one_fact_and_both_histories(mcp):
    # "at 7", not "at seven": since 0.12.0 a copy's "7" the kept fact does not say in digits stops the merge
    # (numbers written as words are not read: test_merge_guard.py); this test is about the merge, not details.
    keep = add(mcp, "The bakery on Third Street opens at 7", keywords=["breakfast"])
    copy = add(mcp, "Third Street's bakery starts selling bread at 7 am", keywords=["pastry"])
    merged, is_error = mcp.call("memory_merge", fact_id=keep, **{"from": [copy]})
    assert not is_error and merged["merged"] == [copy]
    assert merged["keywords"] == ["breakfast", "pastry"]
    found, _ = mcp.call("memory_search", query="Third Street bakery")
    assert [r["fact_id"] for r in found["results"]] == [keep]
    again, _ = mcp.call("memory_add", content="Third Street's bakery starts selling bread at 7 am", origin="said")
    assert again["status"] == "merged" and again["stored"] is False and again["fact_id"] == keep
    history, _ = mcp.call("memory_history", fact_id=keep)
    assert copy in [m["fact_id"] for m in history.get("merged_from", [])]


def test_merge_refuses_ids_that_are_not_integers(mcp):
    keep = add(mcp, "The bakery on Third Street opens at seven")
    other = add(mcp, "Third Street's bakery starts selling bread at 7 am")
    answer, is_error = mcp.call("memory_merge", fact_id=keep, **{"from": [str(other)]})
    assert is_error and "from" in answer["error"]
    found, _ = mcp.call("memory_search", query="Third Street bakery")
    assert {r["fact_id"] for r in found["results"]} == {keep, other}


def test_keywords_make_a_fact_findable_and_leave_the_enrich_list(mcp):
    fid = add(mcp, "Mark gets around town on a blue Vespa")
    listed, _ = mcp.call("memory_enrich")
    assert fid in [f["fact_id"] for f in listed["facts"]]
    before, _ = mcp.call("memory_search", query="скутер")
    assert before["count"] == 0
    updated, is_error = mcp.call("memory_update", fact_id=fid, keywords=["скутер", "motorbike"])
    assert not is_error and updated == {"updated": True, "keywords": ["скутер", "motorbike"]}
    after, _ = mcp.call("memory_search", query="скутер")
    assert [r["fact_id"] for r in after["results"]] == [fid]
    listed, _ = mcp.call("memory_enrich")
    assert fid not in [f["fact_id"] for f in listed["facts"]]


def test_update_does_not_take_a_new_text(mcp):
    fid = add(mcp, "Mark gets around town on a blue Vespa")
    # with valid keywords beside it, so a refusal can only come from the text (review: a bare content was refused
    # merely for missing keywords, and text plus keywords was accepted with the text silently dropped)
    answer, is_error = mcp.call("memory_update", fact_id=fid, content="Mark walks everywhere", keywords=["scooter"])
    assert is_error and "content" in answer["error"]
    found, _ = mcp.call("memory_search", query="blue Vespa")
    assert found["results"][0]["content"] == "Mark gets around town on a blue Vespa"
    listed, _ = mcp.call("memory_enrich")
    assert fid in [f["fact_id"] for f in listed["facts"]]  # nothing changed: still no keywords


def test_an_alias_finds_the_facts_of_the_other_name(mcp):
    fid = add(mcp, "Robert runs the bicycle repair shop", entities=["Robert"])
    answer, is_error = call(mcp, "memory_entity", {"action": "alias", "name": "Robert", "other": "Bob"})
    assert not is_error, answer
    probed, _ = mcp.call("memory_probe", entity="Bob")
    assert [r["fact_id"] for r in probed["results"]] == [fid]
    names, _ = mcp.call("memory_entities")
    assert any(e.get("name") == "Robert" and "Bob" in str(e.get("aliases")) for e in names["entities"])


def test_deleting_a_name_keeps_its_facts(mcp):
    fid = add(mcp, "Robert runs the bicycle repair shop", entities=["Robert"])
    answer, is_error = mcp.call("memory_entity", action="delete", names=["Robert"])
    assert not is_error, answer
    names, _ = mcp.call("memory_entities")
    assert not any(e.get("name") == "Robert" for e in names["entities"])
    found, _ = mcp.call("memory_search", query="bicycle repair shop")
    assert [r["fact_id"] for r in found["results"]] == [fid]


def test_reason_joins_every_named_entity(mcp):
    both = add(mcp, "Robert and Lena moved to Lisbon together", entities=["Robert", "Lena"])
    add(mcp, "Robert runs the bicycle repair shop", entities=["Robert"])
    found, is_error = mcp.call("memory_reason", entities=["Robert", "Lena"])
    assert not is_error and [r["fact_id"] for r in found["results"]] == [both]


def test_review_points_a_near_duplicate_to_merge(mcp):
    first = add(mcp, "The bakery opens at seven every morning")
    second = add(mcp, "The bakery opens at seven every morning daily")
    review, is_error = mcp.call("memory_review")
    assert not is_error
    reasons = {c["fact_id"]: c["reason"] for c in review["candidates"]}
    assert set(reasons) & {first, second} and any(r.startswith("near-duplicate") for r in reasons.values())
    assert "memory_merge" in review["hint"]
    found, _ = mcp.call("memory_search", query="bakery opens seven")
    assert {r["fact_id"] for r in found["results"]} == {first, second}


def test_today_is_the_date_where_the_person_is(home, monkeypatch):
    """«today» was the UTC date: from midnight to 07:00 at UTC+7 an agent's valid_from "today" was yesterday
    (2026-10-31). The store's dates are the machine's. At any moment one of UTC+14 and UTC−12 has another date than UTC."""
    import datetime

    for posix, hours in (("UTC-14", 14), ("UTC+12", -12)):
        monkeypatch.setenv("TZ", posix)
        client = Client(home / posix).start()
        try:
            added, is_error = client.call("memory_add", content=f"Robert started a course {posix}",
                                          valid_from="today", origin="said")
            assert not is_error, added
            version = client.call("memory_history", fact_id=added["fact_id"])[0]["versions"][-1]
        finally:
            client.close()
        there = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=hours))).date().isoformat()
        assert version["valid_from"] == there, (posix, version)


def test_the_store_follows_the_clock_change_without_a_restart(tmp_path):
    """Codex second pass 2026-10-31: the local offset taken once at start stays fixed, so a server running through the
    autumn clock change gave tomorrow's date for an hour. The store's timezone follows the machine's transitions, the
    hour the autumn change repeats too (third pass: both 01:30 came back as the first, one with the wrong offset)."""
    import json
    import os
    import subprocess
    import sys
    import textwrap

    code = textwrap.dedent("""
        import json, sys, datetime
        sys.path.insert(0, sys.argv[1])
        from pathlib import Path
        from holomem.config import load
        from holomem.memory import Memory
        tz = Memory(load(), Path(sys.argv[2])).store.tz
        print(json.dumps([datetime.datetime.fromtimestamp(t, tz).utcoffset().total_seconds() / 3600
                          for t in (1783000000, 1767000000)]))  # July and December 2026
        twice = [1793521800, 1793525400]  # 2026-11-01 08:30Z and 09:30Z: 01:30 PDT, then 01:30 PST
        print(json.dumps([[str(d.time()), d.fold, d.timestamp()] for d in
                          (datetime.datetime.fromtimestamp(t, tz) for t in twice)]))
    """)
    # The US rules written into the zone itself, not left to a zone file: ubuntu-26.04 ships no PST8PDT file (the old
    # names moved to tzdata-legacy), and glibc then took a default rule that ended summer time in October, so the
    # machine itself said 01:30 PDT was 00:30 PST (CI, 2026-11-02). Windows' C runtime reads the short form.
    zone = "PST8PDT" if os.name == "nt" else "PST8PDT,M3.2.0,M11.1.0"
    env = {**os.environ, "TZ": zone, "HOLOMEM_HOME": str(tmp_path / "holo")}
    done = subprocess.run([sys.executable, "-I", "-c", code, str(Path(__file__).resolve().parent.parent),
                           str(tmp_path / "facts.db")], capture_output=True, text=True, env=env, timeout=60)
    assert done.returncode == 0, done.stderr[-1500:]
    offsets, repeated = (json.loads(line) for line in done.stdout.splitlines())
    assert offsets == [-7.0, -8.0]  # summer time, then standard time, in one process
    assert repeated == [["01:30:00", 0, 1793521800], ["01:30:00", 1, 1793525400]]


def test_localtime_tzname_matches_utcoffset_across_clock_change(tmp_path):
    """LocalTime.tzname(dt) formats dt's own offset across DST and repeated autumn hours, not current wall clock."""
    import json
    import os
    import subprocess
    import sys
    import textwrap

    code = textwrap.dedent("""
        import json, sys, datetime
        sys.path.insert(0, sys.argv[1])
        from holomem.memory import LocalTime
        tz = LocalTime()
        print(json.dumps([datetime.datetime.fromtimestamp(t, tz).tzname()
                          for t in (1783000000, 1767000000)]))  # July and December 2026
        print(json.dumps([datetime.datetime.fromtimestamp(t, tz).tzname()
                          for t in (1793521800, 1793525400)]))  # 2026-11-01 01:30 PDT, then 01:30 PST
        assert isinstance(tz.tzname(None), str) and len(tz.tzname(None)) == 5
    """)
    zone = "PST8PDT" if os.name == "nt" else "PST8PDT,M3.2.0,M11.1.0"
    env = {**os.environ, "TZ": zone, "HOLOMEM_HOME": str(tmp_path / "holo")}
    done = subprocess.run([sys.executable, "-I", "-c", code, str(Path(__file__).resolve().parent.parent)],
                          capture_output=True, text=True, env=env, timeout=60)
    assert done.returncode == 0, done.stderr[-1500:]
    seasonal, repeated = (json.loads(line) for line in done.stdout.splitlines())
    assert seasonal == ["-0700", "-0800"]
    assert repeated == ["-0700", "-0800"]


def test_dates_take_today_and_yesterday_as_the_tools_promise(mcp):
    """The tools' schema says a date is "YYYY-MM-DD, 'today' or 'yesterday'"; an agent that believes it must not get
    an error on its first write (seen 2026-10-30: valid_from "today" was refused). Any case, spaces around."""
    import datetime

    today = datetime.date.today()
    yesterday, earlier = today - datetime.timedelta(days=1), (today - datetime.timedelta(days=3)).isoformat()

    def versions(fact_id):
        return mcp.call("memory_history", fact_id=fact_id)[0]["versions"]

    added, is_error = mcp.call("memory_add", content="Robert started a pottery course", valid_from="today",
                               origin="said")
    assert not is_error, added
    assert versions(added["fact_id"])[-1]["valid_from"] == today.isoformat()

    moved = add(mcp, "Lena lives in Lisbon", valid_from=earlier)
    changed, is_error = mcp.call("memory_change", fact_id=moved, content="Lena lives in Porto", valid_from=" Today ")
    assert not is_error, changed
    assert versions(moved)[-1]["valid_from"] == today.isoformat()

    ended = add(mcp, "Mark rents a flat on the river", valid_from=earlier)
    answer, is_error = mcp.call("memory_end", fact_id=ended, valid_to="YESTERDAY")
    assert not is_error, answer
    assert versions(ended)[-1]["valid_to"] == yesterday.isoformat()

    found, is_error = mcp.call("memory_search", query="pottery course", as_of="today")
    assert not is_error and [r["fact_id"] for r in found["results"]] == [added["fact_id"]]
    refused, is_error = mcp.call("memory_add", content="Robert likes green tea", valid_from="tomorrow", origin="said")
    assert is_error and "YYYY-MM-DD" in refused["error"]


@pytest.mark.parametrize("bad_origin", ["guessed", ""])
def test_memory_add_refuses_unknown_origin(mcp, bad_origin):
    """memory_add validates origin against said, confirmed, inferred just as memory_change and memory_correct do."""
    answer, is_error = mcp.call("memory_add", content="CI pipelines run on GitHub Actions.", origin=bad_origin)
    assert is_error and "origin" in answer.get("error", "").lower(), answer
    found, _ = mcp.call("memory_search", query="GitHub Actions")
    assert found["count"] == 0


def test_related_finds_facts_under_an_entity_alias(mcp, tmp_path):
    """memory_related and FactRetriever.related must resolve an entity alias just as probe does."""
    from holomem.engine.retrieval import FactRetriever
    from holomem.engine.store import MemoryStore

    fid = add(mcp, "The billing service runs on PostgreSQL in production", entities=["PostgreSQL"])
    answered, is_error = call(mcp, "memory_entity", {"action": "alias", "name": "PostgreSQL", "other": "PGSQL"})
    assert not is_error, answered
    found, is_error = mcp.call("memory_related", entity="PGSQL")
    assert not is_error and [r["fact_id"] for r in found["results"]] == [fid]

    store = MemoryStore(tmp_path / "direct.db")
    try:
        direct_id = store.add_fact_status("The billing service runs on PostgreSQL in production",
                                          entities=["PostgreSQL"])[0]
        store.add_alias("PostgreSQL", "PGSQL")
        assert [r["fact_id"] for r in FactRetriever(store).related("PGSQL")] == [direct_id]
    finally:
        store.close()


def test_related_fallback_preserves_literal_matches_with_and_without_numpy(tmp_path, monkeypatch):
    """On fallback (no numpy, or no usable HRR vectors), related keeps alias hits and still finds literal matches."""
    from holomem.engine import holographic as hrr
    from holomem.engine.retrieval import FactRetriever
    from holomem.engine.store import MemoryStore

    store = MemoryStore(tmp_path / "fallback.db")
    try:
        literal_id = store.add_fact("Our pgsql backup schedule runs nightly.", category="ops")
        alias_id = store.add_fact_status("Primary customer records live in PostgreSQL.",
                                         category="infra", entities=["PostgreSQL"])[0]
        store.add_alias("PostgreSQL", "PGSQL")
        retriever = FactRetriever(store)

        # Case 1: no usable HRR vectors while numpy may still be available.
        store._write("UPDATE facts SET hrr_vector = NULL")
        assert [r["fact_id"] for r in retriever.related("PGSQL", category="ops")] == [literal_id]
        assert [r["fact_id"] for r in retriever.related("PGSQL")] == [alias_id, literal_id]

        # Case 2: numpy disabled.
        monkeypatch.setattr(hrr, "has_numpy", lambda: False)
        assert [r["fact_id"] for r in retriever.related("PGSQL", category="ops")] == [literal_id]
        assert [r["fact_id"] for r in retriever.related("PGSQL")] == [alias_id, literal_id]
    finally:
        store.close()


def test_related_tops_up_unvectored_literal_matches_with_filters_and_limit(tmp_path):
    """Finding 5: partial HRR vector coverage must preserve HRR-scored order, fill unused
    slots with deduplicated unvectored literal matches, and respect category, min_trust, and limit."""
    from holomem.engine.retrieval import FactRetriever
    from holomem.engine.store import MemoryStore

    store = MemoryStore(tmp_path / "partial.db")
    try:
        ops_id = store.add_fact_status("Our pgsql backup schedule runs nightly.", category="ops", trust=0.95)[0]
        ops2_id = store.add_fact_status(
            "Secondary pgsql standby replica runs nightly.", category="ops", trust=0.75
        )[0]
        infra_id = store.add_fact_status(
            "The service uses a relational database.", entities=["PostgreSQL"], category="infra", trust=0.9
        )[0]
        low_trust_id = store.add_fact_status(
            "Another pgsql note below threshold.", category="ops", trust=0.2
        )[0]
        vec_literal_id = store.add_fact_status(
            "Primary pgsql cluster runs on nvme.", entities=["PostgreSQL"], category="ops", trust=0.85
        )[0]
        store.add_alias("PostgreSQL", "PGSQL")
        # Clear HRR vectors on three facts so store has partial vector coverage
        store._conn.execute(
            "UPDATE facts SET hrr_vector = NULL WHERE fact_id IN (?, ?, ?)", (ops_id, ops2_id, low_trust_id)
        )
        retriever = FactRetriever(store)

        all_ids = [f["fact_id"] for f in retriever.related("PGSQL", limit=10)]
        assert ops_id in all_ids
        assert ops2_id in all_ids
        assert infra_id in all_ids
        assert vec_literal_id in all_ids
        assert low_trust_id not in all_ids
        assert len(all_ids) == len(set(all_ids))  # no duplicate vec_literal_id
        # Scored HRR order is preserved ahead of unvectored fallback matches even when ops_id has higher trust
        assert all_ids.index(infra_id) < all_ids.index(ops_id)
        assert all_ids.index(vec_literal_id) < all_ids.index(ops_id)

        ops_only = [f["fact_id"] for f in retriever.related("PGSQL", category="ops", limit=10)]
        assert ops_only == [vec_literal_id, ops_id, ops2_id]

        ops_limited = [f["fact_id"] for f in retriever.related("PGSQL", category="ops", limit=2)]
        assert ops_limited == [vec_literal_id, ops_id]

        limited = [f["fact_id"] for f in retriever.related("PGSQL", limit=2)]
        assert len(limited) == 2
        assert ops_id not in limited  # two HRR-scored facts fill limit=2 before fallback runs

        high_trust = [f["fact_id"] for f in retriever.related("PGSQL", min_trust=0.88, limit=10)]
        assert vec_literal_id not in high_trust
        assert infra_id in high_trust
        assert ops_id in high_trust
        assert ops2_id not in high_trust
    finally:
        store.close()
