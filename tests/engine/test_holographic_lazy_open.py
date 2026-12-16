"""Opening a store to read from it does not import numpy; the first fact that is ranked does.

The hook opens the store on every prompt, in a new process, and numpy takes a third of its start. The engine asked
for numpy when the store opened and when a retriever was built, before any fact had to be ranked or encoded. It is now
asked where a vector is read, written or compared; what the answer changes (a store written without numpy gets its
vectors from the next writer that has it, a ranking without numpy shifts its weights to words) stays as it was.
Checked in a fresh process each, as test_holographic_lazy_numpy.py does.
"""
from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy")

REPO_ROOT = Path(__file__).resolve().parents[2]
FACT = "The billing service deploys to the staging server with systemd"

_HEAD = f"""
import json, sys
sys.path.insert(0, {str(REPO_ROOT)!r})
from holomem.engine.retrieval import FactRetriever
from holomem.engine.store import MemoryStore
"""


def run(body: str, *args: str) -> dict:
    result = subprocess.run([sys.executable, "-c", _HEAD + body, *args], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.fixture
def db(tmp_path) -> str:
    path = str(tmp_path / "facts.db")
    run("s = MemoryStore(sys.argv[1], hrr_dim=64); s.add_fact(sys.argv[2]); s.close(); print('{}')", path, FACT)
    return path


def test_opening_a_store_and_searching_it_imports_numpy_when_a_fact_is_ranked(db):
    state = run("""
s = MemoryStore(sys.argv[1], hrr_dim=64)
r = FactRetriever(s, hrr_dim=64)
out = {"opened": "numpy" in sys.modules}
out["no_word_found"] = r.search("zxqv wuggle flarn") == []
out["after_a_search_that_finds_nothing"] = "numpy" in sys.modules
out["found"] = [f["content"] for f in r.search("billing service staging")]
out["after_a_search_that_finds"] = "numpy" in sys.modules
print(json.dumps(out))
""", db)
    assert state["opened"] is False, "numpy was imported by opening a store and building a retriever"
    assert state["no_word_found"] is True and state["after_a_search_that_finds_nothing"] is False
    assert state["found"] == [FACT] and state["after_a_search_that_finds"] is True


def test_a_vector_that_is_missing_is_computed_when_the_store_opens(db):
    """Laziness must not leave a store without its vectors: the open that has numpy still repairs them."""
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE facts SET hrr_vector = NULL")
    state = run("""
s = MemoryStore(sys.argv[1], hrr_dim=64)
rows = s.read("SELECT LENGTH(hrr_vector) FROM facts")
print(json.dumps({"sizes": [r[0] for r in rows], "numpy": "numpy" in sys.modules}))
""", db)
    assert state == {"sizes": [4 + 4 * 64], "numpy": True}


def test_a_changed_hrr_dim_is_applied_when_the_store_opens(db):
    state = run("""
s = MemoryStore(sys.argv[1], hrr_dim=32)
rows = s.read("SELECT LENGTH(hrr_vector) FROM facts")
print(json.dumps({"sizes": [r[0] for r in rows], "recorded": s._meta("hrr_dim")}))
""", db)
    assert state == {"sizes": [4 + 4 * 32], "recorded": "32"}


def test_a_ranking_without_numpy_moves_its_weights_to_words(db):
    """The weights are settled when facts are first ranked, as they were when the retriever was built."""
    state = run("""
sys.modules["numpy"] = None  # not installed, as far as an import can tell
s = MemoryStore(sys.argv[1], hrr_dim=64)
r = FactRetriever(s, hrr_dim=64)
found = [f["content"] for f in r.search("billing service staging")]
print(json.dumps({"found": found, "weights": [r.fts_weight, r.jaccard_weight, r.hrr_weight]}))
""", db)
    assert state == {"found": [FACT], "weights": [0.6, 0.4, 0.0]}


def test_an_open_without_numpy_reads_no_stale_rows(db):
    """Stale vectors cannot be encoded without numpy: the open leaves them and does not read their text for it."""
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE facts SET hrr_vector = NULL")
    state = run("""
import sqlite3
seen, connect = [], sqlite3.connect
def traced(*args, **kwargs):
    conn = connect(*args, **kwargs)
    conn.set_trace_callback(seen.append)
    return conn
sqlite3.connect = traced
sys.modules["numpy"] = None  # not installed, as far as an import can tell
s = MemoryStore(sys.argv[1], hrr_dim=64)
rows = s.read("SELECT hrr_vector FROM facts")
found = [f["content"] for f in FactRetriever(s, hrr_dim=64).search("billing service staging")]
print(json.dumps({"vectors": [r[0] for r in rows], "found": found,
                  "stale_read": [q for q in seen if "hrr_vector IS NULL" in q and "content" in q]}))
""", db)
    assert state["vectors"] == [None] and state["found"] == [FACT], "the facts are found by words, as before"
    assert state["stale_read"] == [], "the open read the text of facts it cannot encode"


@pytest.mark.parametrize("case", ["a first add", "a vector to repair", "a changed hrr_dim", "an entity index to rebuild"])
def test_numpy_is_imported_before_the_write_lock_is_taken(db, case):
    """Importing numpy takes tens of milliseconds, more on a slow disk; another process must not wait for it at
    the write lock. A second connection tries BEGIN IMMEDIATE where the import starts: it has to get the lock."""
    if case == "a vector to repair":
        with sqlite3.connect(db) as conn:
            conn.execute("UPDATE facts SET hrr_vector = NULL")
    if case == "an entity index to rebuild":  # built under older rules: the open links every fact again
        with sqlite3.connect(db) as conn:
            conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('entity_rules', '1')")
    dim = 32 if case == "a changed hrr_dim" else 64
    state = run("""
import sqlite3
from holomem.engine import holographic
probes, real = [], holographic.has_numpy
def probing():
    if not holographic._TRIED:  # the call that imports
        other = sqlite3.connect(sys.argv[1], timeout=0, isolation_level=None)
        try:
            other.execute("BEGIN IMMEDIATE")
            other.execute("ROLLBACK")
            probes.append("free")
        except sqlite3.OperationalError:
            probes.append("busy")
        finally:
            other.close()
    return real()
holographic.has_numpy = probing
dim = int(sys.argv[3])
s = MemoryStore(sys.argv[1], hrr_dim=dim)
if sys.argv[2] == "a first add":
    s.add_fact("The nightly backup of the photo archive runs at three in the morning")
sizes = [r[0] for r in s.read("SELECT LENGTH(hrr_vector) FROM facts")]
print(json.dumps({"probes": probes, "sizes": sizes, "dim": s._meta("hrr_dim")}))
""", db, case, str(dim))
    assert state["probes"] == ["free"], "numpy was imported while this process held the write lock"
    assert state["sizes"] == [4 + 4 * dim] * (2 if case == "a first add" else 1), "the vectors are all encoded"
    assert state["dim"] == str(dim)


def test_a_second_handle_on_a_healthy_store_does_not_import_numpy(db):
    """The second open of a file this process has open runs the open's housekeeping in a transaction of its own; with
    every vector current and nothing ranked or written, that is no reason to load numpy."""
    state = run("""
first = MemoryStore(sys.argv[1], hrr_dim=64)
second = MemoryStore(sys.argv[1], hrr_dim=64)
print(json.dumps({"facts": second.read("SELECT COUNT(*) FROM facts")[0][0], "numpy": "numpy" in sys.modules}))
""", db)
    assert state["facts"] == 1, "the second handle reads the file as the first does"
    assert state["numpy"] is False, "numpy was imported by opening a second handle on a healthy store"


def test_a_healthy_open_looks_before_the_lock_to_ask_for_numpy_and_again_under_it(db):
    """The look before the lock only decides whether numpy is asked for there; what the open repairs is what it finds
    under the lock, where nothing can be added after it. A scan of every fact (no index holds a vector's size), twice."""
    state = run("""
import sqlite3
looks, inside, connect = [], [False], sqlite3.connect
def watch(statement):
    if statement.startswith("BEGIN"):
        inside[0] = True
    elif statement.startswith(("COMMIT", "ROLLBACK")):
        inside[0] = False
    elif "hrr_vector IS NULL" in statement:
        looks.append(inside[0])
def traced(*args, **kwargs):
    conn = connect(*args, **kwargs)
    conn.set_trace_callback(watch)
    return conn
sqlite3.connect = traced
s = MemoryStore(sys.argv[1], hrr_dim=64)
print(json.dumps({"looks": looks, "facts": s.read("SELECT COUNT(*) FROM facts")[0][0], "numpy": "numpy" in sys.modules}))
""", db)
    assert state["facts"] == 1 and state["numpy"] is False
    assert state["looks"] == [False, True], "a look before the lock, and one under it (True)"


_RACE = """
import contextlib, subprocess
class Race(MemoryStore):
    once = True

    @contextlib.contextmanager
    def _tx(self):  # the open's first transaction: before it takes the lock, another process writes
        if self.once:
            self.once = False
            subprocess.run([sys.executable, "-c", CHILD, sys.path[0], sys.argv[1]], check=True)
        with super()._tx():
            yield
"""


def race(path: str, child: str, body: str) -> dict:
    """*body* run after Race(path) was opened, while another process ran *child* between its look and its lock."""
    run("s = MemoryStore(sys.argv[1]); s.add_fact('The berry farm opens every Saturday.'); s.close(); print('{}')", path)
    return run(f"CHILD = {child!r}\n" + _RACE + body, path)


def test_a_vector_left_after_the_look_is_repaired_under_the_lock(tmp_path):
    """The store is healthy when the open looks. Before it takes the lock another process, without numpy, adds a fact
    linked to a name its text does not hold: its vector is empty, and only a vector finds it by that name. The open
    repairs what it finds under the lock, so the handle that goes on living gets the fact, not the next open."""
    child = """
import sys
sys.path.insert(0, sys.argv[1])
sys.modules["numpy"] = None
from holomem.engine.store import MemoryStore
with MemoryStore(sys.argv[2]) as s:
    s.add_fact_status("The blueberry farm opens every Tuesday.", entities=["Nimbus"])
"""
    state = race(str(tmp_path / "facts.db"), child, """
a = Race(sys.argv[1])
sizes = [r[0] for r in a.read("SELECT LENGTH(hrr_vector) FROM facts ORDER BY fact_id")]
print(json.dumps({"sizes": sizes, "related": [f["fact_id"] for f in FactRetriever(a).related("Nimbus")]}))
""")
    assert state["sizes"] == [4100, 4100], "a vector the open's look could not have seen was left empty"
    assert state["related"] == [2], "the fact is not found by the name it was linked to"


def test_an_hrr_dim_set_after_the_look_is_put_back_under_the_lock(tmp_path):
    child = """
import sys
sys.path.insert(0, sys.argv[1])
from holomem.engine.store import MemoryStore
MemoryStore(sys.argv[2], hrr_dim=512).close()
"""
    state = race(str(tmp_path / "facts.db"), child, """
a = Race(sys.argv[1])
print(json.dumps({"sizes": [r[0] for r in a.read("SELECT LENGTH(hrr_vector) FROM facts")], "dim": a._meta("hrr_dim"),
                  "found": [f["content"] for f in FactRetriever(a).search("berry farm")]}))
""")
    assert state == {"sizes": [4100], "dim": "1024", "found": ["The berry farm opens every Saturday."]}
