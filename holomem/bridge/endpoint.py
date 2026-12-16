"""holomem's endpoint of the fact bridge `bridge/1` (docs/bridge.md 6.1, 6.2): `holomem bridge endpoint --db <path>`.

One request as UTF-8 bytes on stdin, one answer as UTF-8 bytes on stdout, whatever the exit status: 0 answered (an
operation may still be refused, see its `result`), 2 the request refused as a whole (6.1 steps 1-5, `wrong_store`,
`not_a_source`, `not_a_receiver`), 3 the store not usable (`no_store`, `store_too_new`) or `internal_error`. stderr carries at most the
one line `bridge: <code>`.

The request is checked before the store is touched, in the order of 6.1, and no part of it is ever echoed: an error
answer is `{"protocol": "bridge/1", "error": {"code": ...}}`, nothing else. Then the store is looked at read-only
(SQLite mode=ro) before anything opens it for writing (6.2): a missing file is `no_store` unless `identify` with
`create: true` makes the receiving store, a history newer than this release knows is `store_too_new`, and the store's
own identity is compared with the request's `dst_base` / `store` there, so another file at the path is not written to.
An endpoint writes only into a store meant for it (8.8, T-ID-08): `apply` on a store that is not the pair's receiving
store takes only `begin_run`, `forget` and — in holomem's configured main store — `promote_add` and the edits
(`change`, `correct`, `end`, `resume`, `revert`) of a fact promoted there; anything else is `not_a_receiver` for the
whole request; `identify` with `create: true` only at the pair's inbox path
(`<home>/bridge/<pair>/inbox.db`) and only while that store holds no fact or already is the receiver.
`export` and `lookup` read through a read-only connection: no DDL, no meta key, no receipt (2.7).

Nothing the engine prints or logs reaches the streams: stdout and stderr are taken over while the request is handled
(a warning could quote a value, and stdout is the answer's alone). An exception inside is `internal_error`, by its
code only (2.3).

Promote (13, phase F4): `export` with `purpose: promote` answers only from the pair's receiving store (the inbox),
and the kinds `promote_add` (the main store), `promote_bind` and `promote_clear` (the inbox) are applied like the others.
The inbox is opened without vectors: it builds none, neither HRR vectors nor search by meaning (12.5).
"""
from __future__ import annotations

import contextlib
import io
import json
import logging
import re
import sqlite3
import sys
import threading
from datetime import date
from pathlib import Path

PROTOCOL = "bridge/1"
MAX_BYTES = 8 * 1024 * 1024  # one document (6.1)

# The fields of each request (8.1, 7.1), required and optional.
HEADERS = {
    "identify": ({"protocol", "op", "pair"}, {"create"}),
    "lookup": ({"protocol", "op", "pair", "store", "items"}, {"generation"}),
    "export": ({"protocol", "op", "pair", "store", "linked"}, {"generation", "candidates", "purpose"}),  # 8.1
    "apply": ({"protocol", "op", "pair", "generation", "epoch", "src_side", "dst_base", "ops"}, set()),
}
REVISION = {"content", "category", "tags", "keywords", "entities", "origin", "valid_from", "valid_to",
            "valid_to_exact", "status"}
EXPECT = {"fact_id", "version_id", "fingerprint", "status"}
IDENTITY = {"version_id", "digest"}
LINKED = {"fact_id", "agreed_version", "agreed_fingerprint", "agreed_core_fingerprint"}
LOOKUP_ITEM = {"op_id", "target", "compare"}
_SRC = {"op_id", "kind", "src", "src_fingerprint"}
# Each kind of 8.3: (required, optional).
KINDS = {
    "begin_run": ({"op_id", "kind", "expect_epoch", "last_op"}, set()),
    "add": (_SRC | {"revision"}, set()),
    "link": (_SRC | {"revision", "target", "expect"}, set()),
    "change": (_SRC | {"revision", "target", "expect"}, {"restore_of"}),
    "correct": (_SRC | {"revision", "target", "expect"}, {"restore_of"}),
    "end": (_SRC | {"target", "expect", "valid_to", "valid_to_exact"}, set()),
    "resume": (_SRC | {"revision", "target", "expect"}, {"restore_of"}),
    "revert": (_SRC | {"target", "expect", "restore_of"}, set()),
    "forget": (_SRC | {"target", "identity", "expect_group"}, set()),
    "promote_add": (_SRC | {"revision"}, set()),
    "promote_bind": (_SRC | {"target", "expect", "main", "main_op"}, set()),
    "promote_clear": (_SRC | {"target", "expect", "bind_op"}, set()),
}
LATER_KINDS: dict = {}
_ANY_HEADER = set().union(*(req | opt for req, opt in HEADERS.values()))
_ANY_OP = set().union(*(req | opt for req, opt in KINDS.values()), *LATER_KINDS.values())

_HEX32 = re.compile(r"[0-9a-f]{32}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_FP = re.compile(r"f1:[0-9a-f]{64}")
_CORE = re.compile(r"c1:[0-9a-f]{64}")
_OP_ID = re.compile(r"op1:[0-9a-f]{64}")
_ADDRESS = re.compile(r"[0-9a-f]{32}:[1-9][0-9]{0,18}@[1-9][0-9]{0,18}")
_PAIR = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")  # a name of the configuration, part of meta keys and paths
_ORIGINS = (None, "said", "confirmed", "inferred")
_STATUSES = ("current", "ended")


class Refused(Exception):
    """The request as a whole: *code* of 8.7, *exit* 2 (the request) or 3 (the store)."""

    def __init__(self, code: str, exit_code: int = 2):
        super().__init__(code)
        self.code, self.exit = code, exit_code


def _bad() -> Refused:
    return Refused("bad_request")


# -- 6.1, steps 1-5 ---------------------------------------------------------------------------------------------------

def _pairs(items):
    keys = [key for key, _ in items]
    if len(set(keys)) != len(keys):
        raise _bad()
    return dict(items)


def _constant(_name):
    raise _bad()  # NaN, Infinity, -Infinity


def parse(raw: bytes) -> dict:
    """The request, checked in the order of 6.1; Refused with the code of the first failure. Never echoes the
    input."""
    # step 1: strict UTF-8 without a BOM, one JSON document, an object, no key twice, no NaN, no lone surrogate
    if len(raw) > MAX_BYTES or raw.startswith(b"\xef\xbb\xbf"):
        raise _bad()
    try:
        text = raw.decode("utf-8")
        doc = json.loads(text, object_pairs_hook=_pairs, parse_constant=_constant)
    except Refused:
        raise
    except (UnicodeDecodeError, ValueError, RecursionError):  # JSONDecodeError is a ValueError
        raise _bad() from None
    if not isinstance(doc, dict):
        raise _bad()
    try:
        json.dumps(doc, ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError:  # "\ud800": a string that is not text
        raise _bad() from None
    # step 2
    if doc.get("protocol") != PROTOCOL:
        raise Refused("protocol_mismatch")
    # step 3: an unknown key at any level
    if _unknown_field(doc):
        raise Refused("unknown_field")
    # step 4: an unknown op or kind
    op = doc.get("op")
    if isinstance(op, str) and op not in HEADERS:
        raise Refused("unknown_op")
    if op == "apply" and isinstance(doc.get("ops"), list):
        if any(isinstance(o, dict) and isinstance(o.get("kind"), str) and o["kind"] not in KINDS for o in doc["ops"]):
            raise Refused("unknown_op")
    # step 5: missing fields, types, ranges
    _check(doc)
    return doc


def _extra(obj, allowed: set) -> bool:
    return isinstance(obj, dict) and bool(set(obj) - allowed)


def _unknown_field(doc: dict) -> bool:
    op = doc.get("op")
    req, opt = HEADERS.get(op, (_ANY_HEADER, set())) if isinstance(op, str) else (_ANY_HEADER, set())
    if _extra(doc, req | opt):
        return True
    for o in doc.get("ops") if isinstance(doc.get("ops"), list) else ():
        kind = o.get("kind") if isinstance(o, dict) else None
        allowed = (KINDS[kind][0] | KINDS[kind][1]) if kind in KINDS else LATER_KINDS.get(kind, _ANY_OP)
        if _extra(o, allowed):
            return True
        if isinstance(o, dict) and (_extra(o.get("revision"), REVISION) or _extra(o.get("expect"), EXPECT)
                                    or _extra(o.get("identity"), IDENTITY)):
            return True
    for item in doc.get("items") if isinstance(doc.get("items"), list) else ():
        if _extra(item, LOOKUP_ITEM) or (isinstance(item, dict) and _extra(item.get("compare"), REVISION)):
            return True
    for entry in doc.get("linked") if isinstance(doc.get("linked"), list) else ():
        if _extra(entry, LINKED):
            return True
    return False


def _need(ok: bool) -> None:
    if not ok:
        raise _bad()


def _int(value, low: int = 0) -> bool:
    return type(value) is int and value >= low


def _text(value, pattern: re.Pattern) -> bool:
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def _day(value) -> bool:
    if not isinstance(value, str) or len(value) != 10:
        return False
    try:
        return date.fromisoformat(value).isoformat() == value
    except ValueError:
        return False


def _fields(obj, required: set, optional: set = frozenset()) -> None:
    _need(isinstance(obj, dict) and required <= set(obj) <= required | optional)


def _check_revision(rev, *, kind: str) -> None:
    """A revision as 4.1 carries it, stored as given (4.1: no trimming): a text with no edge whitespace (the store
    would trim it), keywords that the stored form keeps apart (no comma, no line break, no edge whitespace); an
    ended revision has an end not before its start, and not on it when exact (8.8)."""
    _fields(rev, REVISION)
    content, words = rev["content"], rev["keywords"]
    _need(isinstance(content, str) and content and content == content.strip())
    _need(isinstance(rev["category"], str) and rev["category"] != "")
    _need(isinstance(rev["tags"], str))
    _need(isinstance(words, list) and all(isinstance(w, str) and w and w == w.strip() and "," not in w
                                          and "\n" not in w for w in words))
    _need(isinstance(rev["entities"], list) and all(isinstance(e, str) for e in rev["entities"]))
    _need(rev["origin"] in _ORIGINS)
    _need(all(rev[f] is None or _day(rev[f]) for f in ("valid_from", "valid_to")))
    _need(isinstance(rev["valid_to_exact"], bool) and rev["status"] in _STATUSES)
    if rev["status"] == "ended" and kind in ("add", "change", "correct", "resume"):  # written, then ended (8.8)
        start, end = rev["valid_from"], rev["valid_to"]
        _need(end is not None and (not start or end > start or (end == start and not rev["valid_to_exact"])))


# every other kind: current (8.8); an inbox copy may be moved on as it ended (13)
_EXPECT_STATUS = {"resume": ("ended",), "revert": _STATUSES, "promote_bind": _STATUSES, "promote_clear": _STATUSES}


def _check_expect(expect, target, kind: str) -> None:
    _fields(expect, EXPECT)
    _need(expect["fact_id"] == target and _int(expect["version_id"], 1) and _text(expect["fingerprint"], _FP)
          and expect["status"] in _EXPECT_STATUS.get(kind, ("current",)))


def _check_op(o) -> None:
    _need(isinstance(o, dict) and isinstance(o.get("kind"), str))
    kind = o["kind"]
    _fields(o, *KINDS[kind])
    _need(_text(o["op_id"], _OP_ID))
    if kind == "begin_run":
        _need(_int(o["expect_epoch"]) and (o["last_op"] is None or _text(o["last_op"], _OP_ID)))
        return
    _need(_text(o["src"], _ADDRESS) and _text(o["src_fingerprint"], _FP))
    if "revision" in o:
        _check_revision(o["revision"], kind=kind)
    if "target" in o:
        _need(_int(o["target"], 1))
    if "expect" in o:
        _check_expect(o["expect"], o["target"], kind)
    if "restore_of" in o:
        _need(_int(o["restore_of"], 1))
    if kind == "end":
        _need(_day(o["valid_to"]) and isinstance(o["valid_to_exact"], bool))
    if kind == "promote_bind":
        _need(_text(o["main"], _ADDRESS) and _text(o["main_op"], _OP_ID))
    if kind == "promote_clear":
        _need(_text(o["bind_op"], _OP_ID))
    if kind == "forget":
        identity = o["identity"]
        _fields(identity, IDENTITY)
        _need(_int(identity["version_id"], 1) and _text(identity["digest"], _DIGEST))
        _need(isinstance(o["expect_group"], list) and all(_int(i, 1) for i in o["expect_group"]))


def _check(doc: dict) -> None:
    op = doc.get("op")
    _need(isinstance(op, str))
    _fields(doc, *HEADERS[op])
    _need(_text(doc["pair"], _PAIR))
    if op == "identify":
        _need(isinstance(doc.get("create", False), bool))
    elif op == "lookup":
        _need(doc["store"] is None or _text(doc["store"], _HEX32))
        _need("generation" not in doc or _int(doc["generation"]))
        items = doc["items"]
        _need(isinstance(items, list) and items)
        for item in items:
            _need(isinstance(item, dict) and (set(item) == {"op_id"} or set(item) in ({"target"},
                                                                                     {"target", "compare"})))
            if "op_id" in item:
                _need(_text(item["op_id"], _OP_ID))
            else:
                _need(_int(item["target"], 1))
                if "compare" in item:
                    _check_revision(item["compare"], kind="compare")
    elif op == "export":
        _need(doc["store"] is None or _text(doc["store"], _HEX32))
        _need(("generation" not in doc or _int(doc["generation"])) and isinstance(doc.get("candidates", False), bool))
        _need(doc.get("purpose", "promote") == "promote")  # absent (send) or promote (7.1)
        linked = doc["linked"]
        _need(isinstance(linked, list))
        for entry in linked:
            _fields(entry, LINKED)
            _need(_int(entry["fact_id"], 1) and _int(entry["agreed_version"], 1)
                  and _text(entry["agreed_fingerprint"], _FP) and _text(entry["agreed_core_fingerprint"], _CORE))
        _need(len({e["fact_id"] for e in linked}) == len(linked))
    else:  # apply
        _need(_int(doc["generation"]) and _int(doc["epoch"]) and doc["src_side"] in ("holomem", "hermes"))
        _need(_text(doc["dst_base"], _HEX32))
        ops = doc["ops"]
        _need(isinstance(ops, list) and ops)
        for o in ops:
            _check_op(o)


# -- the store, looked at before it is opened (6.2) -------------------------------------------------------------------

def _probe(db: Path, pair: str) -> dict | None:
    """Read-only (mode=ro, no DDL): None when there is no store at *db*; else its history schema, base_id and role
    for *pair*. A file SQLite cannot read as a database, or without `meta`, is no store."""
    if not db.is_file():
        return None
    try:
        con = sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)
    except sqlite3.Error:
        return None
    try:
        rows = dict(con.execute("SELECT key, value FROM meta WHERE key IN (?, ?, ?, ?, ?)",
                                ("schema_version", "history_schema", "bridge_store_id", f"bridge_role:{pair}",
                                 "hrr_dim")).fetchall())
    except sqlite3.DatabaseError:  # not a database, or no meta table
        return None
    finally:
        con.close()
    dim = (rows.get("hrr_dim") or "").strip()
    return {"schema": rows.get("schema_version"), "history": rows.get("history_schema"),
            "base_id": rows.get("bridge_store_id"), "role": rows.get(f"bridge_role:{pair}"),
            "hrr_dim": int(dim) if dim.isdigit() and int(dim) > 0 else None}


def _may_create(db: Path, pair: str, found: dict | None) -> bool:
    """`identify` with `create: true` (8.8): at the pair's inbox path only, on a store that has no fact yet or already
    is the pair's receiver. Read-only."""
    from .orchestrator import inbox_path

    if db.expanduser().resolve() != inbox_path(pair).expanduser().resolve():
        return False
    if found is None or found["role"] == "receiver":
        return True
    con = sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        return con.execute("SELECT 1 FROM facts LIMIT 1").fetchone() is None
    except sqlite3.DatabaseError:  # no facts table: nothing in it
        return True
    finally:
        con.close()


_EDITS = ("change", "correct", "end", "resume", "revert")


def _meant_for(db: Path, pair: str, ops: list[dict]) -> bool:
    """What a store that is not the pair's receiver takes (8.8): `begin_run` and `forget` anywhere; in holomem's main
    store also `promote_add`, and the edits of a fact promoted there (it holds a `promote_add` receipt of the pair
    with result `added` naming that target: `exists` promoted nothing, the fact is the person's own), so a source's
    later edit still reaches the moved copy. Read-only."""
    if all(o["kind"] in ("begin_run", "forget") for o in ops):
        return True
    if not _is_main(db):
        return False
    targets = {int(o["target"]) for o in ops if o["kind"] in _EDITS}
    if any(o["kind"] not in ("begin_run", "forget", "promote_add", *_EDITS) for o in ops):
        return False
    if not targets:
        return True
    con = sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        found = {int(r[0]) for r in con.execute(
            f"SELECT DISTINCT target_fact_id FROM bridge_receipts WHERE pair = ? AND kind = 'promote_add' AND "
            f"result = 'added' AND target_fact_id IN ({', '.join('?' * len(targets))})", (pair, *sorted(targets)))}
    except sqlite3.DatabaseError:  # no receipts table: nothing was promoted here
        return False
    finally:
        con.close()
    return targets <= found


def _is_main(db: Path) -> bool:
    """The store holomem is configured to use (`db_path`): the main store, where promote moves inbox facts (13)."""
    from .. import config

    return db.expanduser().resolve() == config.load().db_path.expanduser().resolve()


def _too_new(found: dict) -> bool:
    from ..engine.history import HISTORY_SCHEMA_VERSION
    from ..engine.store import SCHEMA_VERSION

    schema = (found.get("schema") or "").strip()
    if schema.isdigit() and int(schema) > SCHEMA_VERSION:
        return True
    value = (found.get("history") or "").strip()
    return value.isdigit() and int(value) > HISTORY_SCHEMA_VERSION


def _writer(db: Path, hrr_dim: int | None = None, *, quarantine: bool = False):
    """The store opened for writing: with its own hrr_dim (another one would re-encode every vector; the
    configured one only for a store that records none), the person's trust, the machine's timezone (8.8)."""
    from .. import config
    from ..engine.store import MemoryStore
    from ..memory import LocalTime

    cfg = config.load()
    kind = _quarantined() if quarantine else MemoryStore
    return kind(db, default_trust=cfg.default_trust, hrr_dim=hrr_dim or cfg.hrr_dim, tz=LocalTime())


def _quarantined():
    from ..engine.store import MemoryStore

    class Quarantined(MemoryStore):
        """The pair's receiving store (the inbox): no HRR vector is made of its text, not even when it is opened
        (12.5); search by meaning never reaches it (it is opened by nothing but this endpoint)."""

        _hrr_available = property(lambda self: False, lambda self, value: None)

    return Quarantined


def _reader(db: Path):
    """The store read through a read-only SQLite connection (mode=ro): the engine's read methods, and a write
    would fail. Not in the shared connection registry."""
    from ..engine.store import MemoryStore
    from ..memory import LocalTime

    class ReadOnly(MemoryStore):
        def __init__(self, path: Path):
            self.db_path, self.tz, self.default_trust, self.hrr_dim = path, LocalTime(), 0.5, 1024
            self._key = str(path)
            self._conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, isolation_level=None,
                                         check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._lock = threading.RLock()
            self._entry = {"conn": self._conn, "lock": self._lock, "refs": 1, "migrated": False}

        def close(self) -> None:
            self._conn.close()

    return ReadOnly(db)


# -- the four requests ------------------------------------------------------------------------------------------------

def _head(store, pair: str) -> dict:
    from ..bridge_store import SIDE, header

    return {"protocol": PROTOCOL, "side": SIDE, **header(store, pair)}


def handle(doc: dict, db: Path) -> tuple[int, dict]:
    """(exit status, answer) of a checked request against the store at *db*. Refused for a whole-request refusal."""
    from .. import bridge_store as bs

    op, pair = doc["op"], doc["pair"]
    found = _probe(db, pair)
    creating = op == "identify" and doc.get("create") is True
    if found is None and not creating:
        raise Refused("no_store", 3)
    if found is not None and _too_new(found):
        raise Refused("store_too_new", 3)
    if creating and not _may_create(db, pair, found):  # 8.8, T-ID-08: only the side's own receiving store
        raise Refused("bad_request")
    if op == "identify":
        store = _writer(db, found["hrr_dim"] if found else None,
                        quarantine=creating or (found is not None and found["role"] == bs.ROLE_RECEIVER))
        try:
            try:
                return 0, {"protocol": PROTOCOL, "side": bs.SIDE, **bs.identify(store, pair, create=creating)}
            except bs.SourceOfThePair:
                raise Refused("bad_request") from None
        finally:
            store.close()
    if op in ("lookup", "export") and doc["store"] != found["base_id"]:  # 8.8: a read names its store
        raise Refused("wrong_store")
    if op == "lookup":
        store = _reader(db)
        try:
            with bs._one_snapshot(store):
                return 0, {**_head(store, pair), "items": bs.lookup(store, doc["items"])}
        finally:
            store.close()
    if op == "export":
        promote = doc.get("purpose") == "promote"
        if found["role"] == bs.ROLE_RECEIVER and not promote:  # 8.8, T-ID-04
            raise Refused("not_a_source")
        if promote and found["role"] != bs.ROLE_RECEIVER:  # only the inbox moves facts on (13)
            raise Refused("bad_request")
        store = _reader(db)
        try:
            answer = bs.export(store, pair, linked=doc["linked"], candidates=doc.get("candidates", False),
                               purpose=doc.get("purpose"))
            return 0, {"protocol": PROTOCOL, "side": bs.SIDE, **answer}
        finally:
            store.close()
    if found["base_id"] != doc["dst_base"]:  # 8.3 step 1, before the store is opened for writing (3.1)
        raise Refused("wrong_store")
    if found["role"] != bs.ROLE_RECEIVER and not _meant_for(db, pair, doc["ops"]):  # 8.8, T-ID-08
        raise Refused("not_a_receiver")
    store = _writer(db, found["hrr_dim"], quarantine=found["role"] == bs.ROLE_RECEIVER)
    try:
        receiver = bs.Receiver(store, pair=pair, generation=doc["generation"], epoch=doc["epoch"],
                               src_side=doc["src_side"], dst_base=doc["dst_base"])
        results = []
        for o in doc["ops"]:
            try:
                results.append(receiver.apply(o))
            except ValueError:  # a value the store refuses (a date, an end before the start): nothing written
                results.append({"op_id": o["op_id"], "result": "bad_request"})
        head = bs.header(store, pair)
        return 0, {"protocol": PROTOCOL, "side": bs.SIDE, "base_id": head["base_id"], "epoch": head["epoch"],
                   "generation": head["generation"], "results": results}
    finally:
        store.close()


def _error(code: str) -> dict:
    return {"protocol": PROTOCOL, "error": {"code": code}}


def answer(raw: bytes, db: Path) -> tuple[int, dict]:
    """(exit status, answer) for the request bytes *raw*: never raises, never echoes."""
    try:
        return handle(parse(raw), db)
    except Refused as refused:
        return refused.exit, _error(refused.code)
    except Exception:  # noqa: BLE001 - its message may quote a value: the code only (6.1, 2.3)
        return 3, _error("internal_error")


def _read(stream) -> bytes:
    """The request: at most MAX_BYTES + 1 bytes kept; the rest is read and dropped, so the sender is not left
    blocked on a full pipe."""
    data = stream.read(MAX_BYTES + 1)
    while stream.read(1 << 20):
        pass
    return data


def main(db: str) -> int:
    """`holomem bridge endpoint --db <path>`: the request on stdin, the answer on stdout (bytes)."""
    out, err = sys.stdout, sys.stderr
    raw = _read(sys.stdin.buffer)
    logging.getLogger().addHandler(logging.NullHandler())  # no last-resort handler printing to stderr
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        status, reply = answer(raw, Path(db))
    out.buffer.write(json.dumps(reply, ensure_ascii=False).encode("utf-8"))
    out.buffer.flush()
    if "error" in reply:
        err.buffer.write(f"bridge: {reply['error']['code']}\n".encode("ascii"))
        err.buffer.flush()
    return status
