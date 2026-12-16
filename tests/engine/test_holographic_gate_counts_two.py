"""The relevance gate counts who else holds a word only as far as it needs to.

A message that shares one ordinary word with a fact ("What day is today?" and "day") is not about that fact when
another fact holds the word too. That is a question of two or more, so once a second fact is found the rest need not
be looked at; the gate used to analyse every fact of the store for it, in a process that starts for every prompt, which
at a few thousand facts took longer than the rest of the hook together. What the gate lets through does not change:
- a word held by two facts leaves a lone shared word out, and one held by a single fact recalls it, though the index
  also finds longer words that begin with it ("car" in "carpet"): who holds the word itself is decided on the texts;
- stopping early leaves the analysis cache as the full read left it: a fact forgotten through another handle of the
  store does not stay in the cache of a retriever that lives on.
None of this needs numpy: the gate and the cache are the engine's own words.
"""
from __future__ import annotations

import pytest

from holomem.engine import retrieval
from holomem.engine.retrieval import FactRetriever
from holomem.engine.store import MemoryStore

DAY_FACTS = [
    "Every day starts with a long walk through the park",
    "The tax office is closed every day after four o'clock",
    "Rain is forecast for the first day of the trip",
]
OTHER_FACTS = [f"The {name} server runs the {job} job at {hour} o'clock" for name, job, hour in (
    ("billing", "export", 3), ("staging", "backup", 4), ("mail", "sync", 5), ("build", "cleanup", 6),
    ("search", "reindex", 7), ("photo", "archive", 8), ("print", "queue", 9), ("video", "encode", 10),
    ("music", "scan", 11), ("chat", "rotate", 12), ("proxy", "refresh", 13), ("vault", "seal", 14))]
CAR, CARPET = "Marta parked the car in the garage on Elm Street", "The carpet in the hall is blue and thick"
SECOND_CAR = "Peter sold the car in the spring"
CAR_QUERY = "What did we do with the car yesterday?"


@pytest.fixture
def make(tmp_path):
    """A store of the given facts and a retriever over it; closed after the test."""
    stores = []

    def build(facts):
        store = MemoryStore(str(tmp_path / "facts.db"), hrr_dim=64)
        stores.append(store)
        for text in facts:
            store.add_fact(text)
        return store, FactRetriever(store, hrr_dim=64)

    yield build
    for store in stores:
        store.close()


def analysed_by(monkeypatch, retriever, query: str, candidates: list[dict]):
    """(what the gate keeps, the texts it analysed) for *candidates*, counted from the call of relevant()."""
    seen: list[str] = []
    real = retrieval.analyze

    def counting(text):
        seen.append(text)
        return real(text)

    monkeypatch.setattr(retrieval, "analyze", counting)
    return retriever.relevant(query, candidates, 0.3), seen


def test_a_word_held_by_two_facts_is_not_counted_past_the_second(monkeypatch, make):
    _, retriever = make([*DAY_FACTS, *OTHER_FACTS])
    query = "What day is today?"
    candidates = retriever.search(query, limit=15)
    assert {f["content"] for f in candidates} == set(DAY_FACTS)
    kept, seen = analysed_by(monkeypatch, retriever, query, candidates)
    assert kept == [], "one shared ordinary word of a longer message recalls a fact that others hold too"
    untouched = [text for text in OTHER_FACTS if any(text in s for s in seen)]
    assert untouched == [], "the gate analysed facts after the second one that holds the word"


def test_a_word_only_a_longer_word_shares_does_not_make_two_holders(make):
    """The index counts "carpet" for "car"; the one fact that says car is still the only one that holds it."""
    _, retriever = make([CAR, CARPET, *OTHER_FACTS])
    assert [f["content"] for f in retriever.relevant(CAR_QUERY, retriever.search(CAR_QUERY, limit=15), 0.3)] == [CAR]


def test_a_second_fact_that_says_the_word_leaves_it_out(monkeypatch, make):
    _, retriever = make([CAR, SECOND_CAR, *OTHER_FACTS])
    candidates = retriever.search(CAR_QUERY, limit=15)
    assert {f["content"] for f in candidates} == {CAR, SECOND_CAR}
    kept, seen = analysed_by(monkeypatch, retriever, CAR_QUERY, candidates)
    assert kept == []
    assert [text for text in OTHER_FACTS if any(text in s for s in seen)] == []


def test_a_forgotten_fact_leaves_the_cache_after_a_gate_that_stopped_early(tmp_path, make):
    """A retriever that lives on (a server) keeps the analyses of the facts it has read. Another handle forgets one
    fact and deletes more than the cache may hold over (a projection's bulk delete): the next read trims them, also
    when the gate that made it stopped at the second holder of its word."""
    store, retriever = make([*DAY_FACTS[:2], "The vault code of the old shed is 4711"])
    forgotten = max(row[0] for row in store.read("SELECT fact_id FROM facts"))
    store._write("INSERT INTO facts (content) VALUES " + ", ".join("(?)" for _ in range(1100)),
                 [f"Entry {n} of the archive log" for n in range(1100)])
    retriever._texts()  # every fact read once: all of them are cached
    assert forgotten in retriever._current.cache
    other = MemoryStore(str(tmp_path / "facts.db"), hrr_dim=64)
    try:
        other._write("DELETE FROM facts WHERE content LIKE 'Entry %'")
        assert other.remove_fact(forgotten)
    finally:
        other.close()
    query = "What day is today?"
    assert retriever.relevant(query, retriever.search(query, limit=15), 0.3) == []  # both day facts hold it: stops there
    assert forgotten not in retriever._current.cache, "the forgotten fact is still cached in the retriever"
    assert retriever.search("vault code of the old shed", limit=15) == []
