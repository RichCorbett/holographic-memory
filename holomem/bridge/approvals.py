"""The owner's answers on the PC (docs/bridge.md 5, phase F5): `holomem bridge candidates|show|resolve <pair>`.

Two questions, never folded into one, and neither a confirmation of truth (5, 2.5, T-APR-01):

- **send** — which facts of holomem's source stores of the pair may go to the other side: a `send` approval of one
  revision, in the source store (5.2);
- **move** — which facts the other side sent into the pair's inbox may move on into holomem's main store (13): a
  `move` approval of the inbox copy's revision, in the inbox. Only for a pair with a main store, only for an inbox
  fact the journal links (`active`, no move under way), and no earlier than `move_after_days` days (a setting of the
  pair, MOVE_AFTER_DAYS by default) after the fact arrived — its first `add` / `link` receipt in the inbox.

A candidate is a current fact whose current fingerprint has no approval of its kind, no `exclude` decision and no rule
of the pair (5.2, 5.4). Candidates are shown in batches of at most BATCH_SIZE facts of one topic: the name most of the
waiting facts share (when at least two share it), else the category (5.1).

- `candidates` reads only (2.7): the counts, and the batches as addresses and fingerprints — never a text, a name or a
  category (a batch says only whether its topic is a name or a category). The dream keeps the counts (T-APR-09).
- `show` loads the texts only now: in the write transaction that records the batch it reads every item again and
  shows only a fact still current with the fingerprint it was queued with — one forgotten, merged, ended or changed
  since drops out (T-APR-09). What is shown is numbered 1… and recorded as the batch, its items fixed; an unanswered
  batch of the pair and purpose shown before in that store expires. The first batch of a store tells the owner where
  the text goes (5.1). The texts go to stdout and nowhere else: the session that runs the dream's skill.
- `resolve` takes the owner's answer — `all`, `all_but N…`, `none`, `never entity [NAME]` / `never category` — against
  the batch's `items` as stored, never a batch built again (T-APR-02), in one transaction. An item whose fingerprint
  moved on since is decided neither way: `changed_since_approval`, and it comes back as a new question (T-APR-03); a
  fact gone since (forgotten, merged, ended) is `gone`. `none` and the numbers of `all_but` write `exclude` decisions;
  `never` writes a rule of the pair with `from_batch`. A `move` is `bridge_store.record_move`, which the next `sync`
  carries out (13).

Who answers (5.3): on the PC the owner is the local session that runs the dream's skill. These commands are local
only — no network; the endpoint, the one thing another machine reaches, has no request for them — and every decision
names `local`.
"""
from __future__ import annotations

import json
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .. import bridge_store as bs
from . import endpoint
from .journal import Journal
from .orchestrator import PairError, journal_path

BATCH_SIZE = 10
REVIEW_SIZE = 50  # what `show` puts before the agent at once (5.1, revision 5): every waiting fact, topic after topic
MOVE_AFTER_DAYS = 7  # the plan's default; a pair's own: `move_after_days` of its configuration
PURPOSES = ("send", "move")
ANSWERS = ("all", "all_but", "none", "never")
AGENT = "agent"  # decided_by of what the agent kept back on its own (5.1): an exclude, never a send or a move
APPROVAL = {"send": "send", "move": "move"}
# The way the facts of a batch take, and so its rules (5.4): a source's facts go to Hermes; the inbox's came from it.
DIRECTION = {"send": "holomem->hermes", "move": "hermes->holomem"}
NOTICE = ("The texts of this batch now enter the context of the model that runs this session (its provider) and the "
          "history of this session. Tell the person so, in their language, before the texts.")
_TS = "%Y-%m-%d %H:%M:%S"  # receipts' `at`: UTC


class Refusal(Exception):
    """A request that cannot be answered: *code*, never a text."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


# -- the pair --------------------------------------------------------------------------------------------------------

def _pair(name: str) -> dict:
    """The pair's stores, links and settings, from its journal opened read-only. PairError without one (2)."""
    path = journal_path(name)
    if not path.is_file():
        raise PairError("no_pair")
    with Journal(path, readonly=True) as journal:
        pair, stores, links = journal.pair(), journal.stores(), journal.links()
    days = pair.get("move_after_days")
    return {"name": name, "stores": stores, "links": links,
            "move_after_days": MOVE_AFTER_DAYS if days is None else int(days)}


def _places(pair: dict, purpose: str) -> list[dict]:
    """The stores a purpose asks about: holomem's sources (send); holomem's inbox, when the pair has a main store to
    move into (move)."""
    stores = pair["stores"]
    if purpose == "send":
        return [s for s in stores if s["side"] == "holomem" and s["role"] == "source"]
    if not any(s["role"] == "main" for s in stores):
        return []
    return [s for s in stores if s["side"] == "holomem" and s["role"] == "receiver"]


def _probe(pair: dict, row: dict) -> dict | None:
    """The store at the row's path, looked at read-only: None when there is none yet; `store_too_new`, and
    `wrong_store` for another file at a bound path (3.1) — nothing is read from it."""
    found = endpoint._probe(Path(row["path"]), pair["name"])
    if found is None:
        return None
    if endpoint._too_new(found):
        raise Refusal("store_too_new")
    if row["base_id"] and found["base_id"] != row["base_id"]:
        raise Refusal("wrong_store")
    return found


# -- candidates --------------------------------------------------------------------------------------------------------

def _fact_ids(store, pair: dict, row: dict, purpose: str) -> list[int]:
    if purpose == "send":
        return [int(r[0]) for r in store.read("SELECT fact_id FROM facts ORDER BY fact_id")]
    return sorted(int(ln["b_fact"]) for ln in pair["links"]
                  if ln["b_store"] == row["label"] and ln["state"] == "active" and not ln["promote"])


def _arrived(store, pair: str, fact_id: int) -> str | None:
    """When the fact first arrived in the inbox: its oldest `add` / `link` receipt of the pair (UTC)."""
    if not bs._table_ready(store, "bridge_receipts"):
        return None
    rows = store.read("SELECT MIN(at) FROM bridge_receipts WHERE pair = ? AND target_fact_id = ? AND kind IN "
                      "('add', 'link') AND result IN ('added', 'linked')", (pair, fact_id))
    return rows[0][0] if rows else None


def _came_over_a_bridge(store, base: str | None) -> set[int]:
    """The facts of this store a bridge wrote or bound here — its `add` (a promote's first step too) or `link` receipt
    of any pair. A source offers none of them to send (5.2): they are the other side's own facts, and with two pairs
    (`<pair>-in` moving into the main store, `<pair>-out` sending from it) they would go back where they came from."""
    if not base or not bs._table_ready(store, "bridge_receipts"):
        return set()
    return {int(r[0]) for r in store.read("SELECT DISTINCT target_fact_id FROM bridge_receipts WHERE result IN "
                                         "('added', 'linked') AND target_fact_id IS NOT NULL AND dst_base = ?",
                                         (base,))}  # this store's own receipts: not ones a restored copy carried in


def _waiting(store, pair: dict, row: dict, purpose: str, now: datetime | None) -> tuple[list[tuple], int]:
    """([(fact_id, fingerprint, category, name keys)] waiting for the owner, how many inbox facts are still held by
    the pair's delay), read in the caller's snapshot."""
    try:
        key = bs._key(store)
    except Exception:  # noqa: BLE001 - HistoryUnavailable: a store without a history has nothing to approve
        return [], 0
    name = pair["name"]
    decisions = bs._decisions(store, name)
    rules = bs._rules(store, name, DIRECTION[purpose].partition("->")[0])
    until = None
    if purpose == "move":
        now = now or datetime.now(timezone.utc)
        until = (now.astimezone(timezone.utc) - timedelta(days=pair["move_after_days"])).strftime(_TS)
    waiting, held = [], 0
    arrived_here = _came_over_a_bridge(store, bs._meta(store, bs.STORE_ID_KEY)) if purpose == "send" else set()
    for fact_id in _fact_ids(store, pair, row, purpose):
        if fact_id in arrived_here:  # the other side's own fact, moved or linked here by a pair: never sent back
            continue
        own = None if bs.unsettled(store, fact_id) else bs.revision_of(store, fact_id)
        if own is None or own[0]["status"] != "current":  # unsettled (8.8), gone, merged or ended: nothing to ask
            continue
        rev, keys = own
        decided, fp = decisions.get(fact_id, {}), bs.fingerprint(key, rev, keys)
        if decided.get("exclude") or fp in decided.get(APPROVAL[purpose], ()) \
                or rev["category"] in rules["exclude_category"] or set(keys) & rules["exclude_entity"]:
            continue
        if until is not None:
            arrived = _arrived(store, name, fact_id)
            if arrived is None or arrived > until:
                held += 1
                continue
        waiting.append((fact_id, fp, rev["category"], keys))
    return waiting, held


def _batches(waiting: list[tuple], base: str) -> list[dict]:
    """At most BATCH_SIZE facts of one topic each (5.1): the name most of the waiting facts share, when at least two
    share it, else the category; the biggest topic first. {"topic": (kind, value), "items": [[n, address, fp], …]}."""
    shared = Counter(k for *_, keys in waiting for k in keys)
    groups: dict[tuple[str, str], list] = {}
    for fact_id, fp, category, keys in waiting:
        name = min(keys, key=lambda k: (-shared[k], k)) if keys else None
        topic = ("entity", name) if name is not None and shared[name] > 1 else ("category", category)
        groups.setdefault(topic, []).append((fact_id, fp))
    batches = []
    for topic, members in sorted(groups.items(), key=lambda g: (-len(g[1]), g[0])):
        for start in range(0, len(members), BATCH_SIZE):
            chunk = members[start:start + BATCH_SIZE]
            batches.append({"topic": topic, "items": [[n, f"{base}:{fact_id}", fp]
                                                      for n, (fact_id, fp) in enumerate(chunk, 1)]})
    return batches


def _scan_store(store, pair: dict, row: dict, purpose: str, now: datetime | None) -> tuple[int, int, list[dict]]:
    """(waiting, held, batches) of one store, in one snapshot. A store the bridge never identified has no addresses
    yet: the count, no batches."""
    with bs._one_snapshot(store):
        waiting, held = _waiting(store, pair, row, purpose, now)
        base = bs._meta(store, bs.STORE_ID_KEY)
    return len(waiting), held, (_batches(waiting, base) if base else [])


def candidates(name: str, *, now: datetime | None = None) -> dict:
    """Read only (2.7): per purpose, how many facts wait (`pending`; for move also `held`, younger than the pair's
    delay) and their batches as addresses and fingerprints — what a dream may queue. No text, name or category."""
    pair = _pair(name)
    out: dict = {"pair": name}
    for purpose in PURPOSES:
        found = {"pending": 0, "batches": []}
        if purpose == "move":
            found["held"] = 0
        for row in _places(pair, purpose):
            if _probe(pair, row) is None:
                continue
            store = endpoint._reader(Path(row["path"]))
            try:
                pending, held, batches = _scan_store(store, pair, row, purpose, now)
            finally:
                store.close()
            found["pending"] += pending
            if purpose == "move":
                found["held"] += held
            found["batches"] += [{"store": row["label"], "topic": b["topic"][0], "items": b["items"]} for b in batches]
        out[purpose] = found
    return out


# -- show --------------------------------------------------------------------------------------------------------------

def _fact_of(address, base: str | None) -> int | None:
    """The fact id of "base_id:fact_id" in the store *base*, else None."""
    head, _, tail = str(address).partition(":")
    return int(tail) if base and head == base and tail.isdigit() else None


def _now_of(store, fact_id: int, key: bytes) -> tuple[dict, list[str], str] | None:
    """(revision, name keys, fingerprint) of a fact that is current now; None for anything else."""
    own = None if bs.unsettled(store, fact_id) else bs.revision_of(store, fact_id)
    if own is None or own[0]["status"] != "current":
        return None
    rev, keys = own
    return rev, keys, bs.fingerprint(key, rev, keys)


def _record(store, name: str, purpose: str, items: list) -> dict | None:
    """In one write transaction: every queued item read again, the ones still current with the queued fingerprint
    shown — the texts loaded here and nowhere before —, an open batch of the pair and purpose expired, the new one
    recorded with the items as shown. None when none is left."""
    with store._lock, store._tx():
        bs._ensure_tables(store)
        base, key = bs._meta(store, bs.STORE_ID_KEY), bs._key(store)
        first = store._one("SELECT 1 FROM bridge_batches WHERE pair = ? LIMIT 1", (name,)) is None
        shown = []
        for item in items:
            fact_id = _fact_of(item[1], base)
            found = None if fact_id is None else _now_of(store, fact_id, key)
            if found is None or found[2] != item[2]:  # forgotten, merged, ended or changed while it waited
                continue
            rev, keys, fp = found
            shown.append({"n": len(shown) + 1, "address": f"{base}:{fact_id}", "fingerprint": fp, "rev": rev,
                          "keys": keys})
        if not shown:
            return None
        store._write("UPDATE bridge_batches SET state = 'expired' WHERE pair = ? AND purpose = ? AND state = 'open'",
                     (name, purpose))
        batch_id = bs.record_batch(store, name, purpose, [[s["n"], s["address"], s["fingerprint"]] for s in shown])
    return {"batch_id": batch_id, "first": first, "shown": shown, "dropped": len(items) - len(shown)}


def _named(topic: tuple[str, str], shown: dict) -> dict:
    """A fact's topic as the person reads it: an entity by the name the fact declares, not by its key."""
    kind, value = topic
    if kind == "entity":
        value = next((n for n, k in zip(shown["rev"]["entities"], shown["keys"]) if k == value), value)
    return {"kind": kind, "name": value}


def show(name: str, purpose: str = "send", *, now: datetime | None = None) -> dict:
    """One batch of every fact waiting for the owner's decision of *purpose*, topic after topic, up to REVIEW_SIZE
    (5.1, revision 5: the agent picks first), recorded, with its texts: {"pair", "purpose", "store", "batch_id",
    "facts": [{"n", "text", "category", "topic": {"kind", "name"}}], "waiting_after", "dropped", "notice" (the first
    batch of a store)}; {"batch_id": None, "waiting": 0} when nothing waits. The agent may keep facts of it back with
    `exclude` before the owner answers once for the rest."""
    if purpose not in PURPOSES:
        raise Refusal("bad_request")
    pair = _pair(name)
    for row in _places(pair, purpose):
        found = _probe(pair, row)
        if found is None or (purpose == "move" and found["role"] != bs.ROLE_RECEIVER):
            continue
        store = endpoint._writer(Path(row["path"]), found["hrr_dim"], quarantine=found["role"] == bs.ROLE_RECEIVER)
        try:
            if found["base_id"] is None:  # a source never identified: its first contact (3.1), so it has addresses
                bs.identify(store, name)
            pending, _held, batches = _scan_store(store, pair, row, purpose, now)
            topic = {item[1]: b["topic"] for b in batches for item in b["items"]}
            done = _record(store, name, purpose, [item for b in batches for item in b["items"]][:REVIEW_SIZE])
            if done is None:
                continue
            answer = {"pair": name, "purpose": purpose, "store": row["label"], "batch_id": done["batch_id"],
                      "facts": [{"n": s["n"], "text": s["rev"]["content"], "category": s["rev"]["category"],
                                 "topic": _named(topic[s["address"]], s)} for s in done["shown"]],
                      "waiting_after": max(pending - len(done["shown"]) - done["dropped"], 0), "dropped": done["dropped"],
                      "keep_back_with": f"holomem bridge exclude {name} {done['batch_id']} N [N ...]",
                      "answer_with": f"holomem bridge resolve {name} {done['batch_id']} all | all_but N [N ...] "
                                     "| none | never entity [NAME] | never category [NAME]"}
            if done["first"]:
                answer["notice"] = NOTICE
            return answer
        finally:
            store.close()
    return {"pair": name, "purpose": purpose, "batch_id": None, "waiting": 0}


# -- resolve -----------------------------------------------------------------------------------------------------------

def _holding(pair: dict, batch_id: str) -> tuple[dict, dict] | None:
    """(store row, probe) of the store that recorded *batch_id* for the pair, looked for read-only."""
    for purpose in PURPOSES:
        for row in _places(pair, purpose):
            found = _probe(pair, row)
            if found is None:
                continue
            store = endpoint._reader(Path(row["path"]))
            try:
                hit = bs._table_ready(store, "bridge_batches") and store.read(
                    "SELECT 1 FROM bridge_batches WHERE batch_id = ? AND pair = ? AND purpose = ?",
                    (batch_id, pair["name"], purpose))
            finally:
                store.close()
            if hit:
                return row, found
    return None


def resolve(name: str, batch_id: str, answer: str, *, but=(), never: str | None = None,
            value: str | None = None) -> dict:
    """The owner's answer to a shown batch (5.1), against its items as stored, in one transaction. Answers the
    ordinals by outcome (`approved`, `excluded`, `changed_since_approval`, `gone`, `already_decided` — what the agent
    kept back before, which the answer leaves as it is, even "all") and the rule added (its kind and the key the
    owner excluded, 14). "Never such" names its topic, a name or a category one of the undecided items has; without
    a name, the one the items share. Refusal `unknown_batch` / `resolved` / `expired` for a batch that is not open,
    `bad_request` for an answer the batch cannot take."""
    from ..engine.entity_names import entity_key

    if answer not in ANSWERS:
        raise Refusal("bad_request")
    pair = _pair(name)
    held = _holding(pair, str(batch_id))
    if held is None:
        raise Refusal("unknown_batch")
    row, found = held
    store = endpoint._writer(Path(row["path"]), found["hrr_dim"], quarantine=found["role"] == bs.ROLE_RECEIVER)
    try:
        with store._lock, store._tx():
            got = store._one("SELECT items, state, purpose FROM bridge_batches WHERE batch_id = ? AND pair = ?",
                             (str(batch_id), name))
            if got is None:
                raise Refusal("unknown_batch")
            if got["state"] != "open":
                raise Refusal("expired" if got["state"] == "expired" else "resolved")
            purpose, items = got["purpose"], json.loads(got["items"])
            base, key = bs._meta(store, bs.STORE_ID_KEY), bs._key(store)
            but = {int(n) for n in but}
            if (answer == "all_but") != bool(but) or not but <= {int(i[0]) for i in items}:
                raise Refusal("bad_request")  # "all but" without numbers, or numbers the batch does not have
            done: dict = {"approved": [], "excluded": [], "changed_since_approval": [], "gone": [],
                          "already_decided": []}
            decided = _decided(store, name, str(batch_id))
            live = []
            for ordinal, address, fp in items:
                fact_id = _fact_of(address, base)
                now = None if fact_id is None else _now_of(store, fact_id, key)
                if (fact_id, fp) in decided:  # the agent kept it back (5.1): the owner's answer is about the rest
                    done["already_decided"].append(ordinal)
                elif now is None:
                    done["gone"].append(ordinal)
                elif now[2] != fp:  # it moved on since it was shown: neither way, a new question (T-APR-03)
                    done["changed_since_approval"].append(ordinal)
                else:
                    live.append((ordinal, fact_id, fp, now[0], now[1]))
            rule = None
            if answer == "never":
                if never == "category":
                    values = {rev["category"] for *_, rev, _keys in live}
                    values = {value} & values if value else values
                elif never == "entity":
                    if value:  # a batch of several topics: the name of one of its facts
                        values = {entity_key(value)} & {k for *_, keys in live for k in keys}
                    else:
                        values = set.intersection(*(set(k) for *_, k in live)) if live else set()
                else:
                    raise Refusal("bad_request")
                if len(values) != 1:  # no such topic the items share, or several names and none was picked
                    raise Refusal("bad_request")
                rule = {"kind": f"exclude_{never}", "value": values.pop()}
                bs.add_rule(store, name, DIRECTION[purpose], rule["kind"], rule["value"], from_batch=str(batch_id))
            else:
                for ordinal, fact_id, fp, _rev, _keys in live:
                    yes = answer == "all" or (answer == "all_but" and ordinal not in but)
                    if yes and purpose == "move":
                        bs.record_move(store, name, fact_id, batch_id=str(batch_id))  # the revision just checked
                    else:
                        bs.record_approval(store, name, fact_id, fp, APPROVAL[purpose] if yes else "exclude",
                                           batch_id=str(batch_id))
                    done["approved" if yes else "excluded"].append(ordinal)
            store._write("UPDATE bridge_batches SET state = 'resolved' WHERE batch_id = ?", (str(batch_id),))
    finally:
        store.close()
    return {"pair": name, "batch_id": str(batch_id), "purpose": purpose, **done, **({"rule": rule} if rule else {})}


def _decided(store, name: str, batch_id: str) -> set[tuple[int, str]]:
    """(fact_id, fingerprint) of the batch's items decided already: what the agent kept back (5.1)."""
    return {(int(r[0]), r[1]) for r in store.read(
        "SELECT fact_id, fingerprint FROM bridge_approvals WHERE pair = ? AND batch_id = ?", (name, batch_id))}


def _open_batch(store, name: str, batch_id: str) -> tuple[str, list]:
    """(purpose, items) of an open batch, inside the caller's write transaction; Refusal otherwise."""
    got = store._one("SELECT items, state, purpose FROM bridge_batches WHERE batch_id = ? AND pair = ?",
                     (batch_id, name))
    if got is None:
        raise Refusal("unknown_batch")
    if got["state"] != "open":
        raise Refusal("expired" if got["state"] == "expired" else "resolved")
    return got["purpose"], json.loads(got["items"])


def exclude(name: str, batch_id: str, numbers) -> dict:
    """The agent keeps facts of a shown batch back on its own (5.1, revision 5): technical, transient, outdated or
    duplicate ones are never put to the owner. Only `exclude` decisions (`decided_by` agent) — nothing is ever sent or
    moved this way, so no owner's word is needed; the batch stays open for the owner's one answer about the rest. An
    item changed or gone since showing is left undecided. Answers ordinals: `excluded`, `changed_since_approval`,
    `gone`, `already_sent` — a fact this pair already sent or moved (an approval of an earlier revision): an exclusion
    is of the whole fact and would freeze the other side's copy at its old revision without the owner's word, so the
    agent leaves it to the owner (5.1) —, and `left` — the ones the owner still decides. Refusal `bad_request` for no numbers or numbers the batch
    does not have; `unknown_batch` / `resolved` / `expired` for a batch that is not open."""
    numbers = {int(n) for n in numbers}
    pair = _pair(name)
    held = _holding(pair, str(batch_id))
    if held is None:
        raise Refusal("unknown_batch")
    row, found = held
    store = endpoint._writer(Path(row["path"]), found["hrr_dim"], quarantine=found["role"] == bs.ROLE_RECEIVER)
    try:
        with store._lock, store._tx():
            purpose, items = _open_batch(store, name, str(batch_id))
            if not numbers or not numbers <= {int(i[0]) for i in items}:
                raise Refusal("bad_request")
            base, key = bs._meta(store, bs.STORE_ID_KEY), bs._key(store)
            done: dict = {"excluded": [], "changed_since_approval": [], "gone": [], "already_sent": []}
            approved = bs._decisions(store, name)
            for ordinal, address, fp in items:
                if int(ordinal) not in numbers:
                    continue
                fact_id = _fact_of(address, base)
                now = None if fact_id is None else _now_of(store, fact_id, key)
                if fact_id is not None and approved.get(fact_id, {}).get(APPROVAL[purpose]):
                    done["already_sent"].append(ordinal)
                elif now is None:
                    done["gone"].append(ordinal)
                elif now[2] != fp:
                    done["changed_since_approval"].append(ordinal)
                else:
                    bs.record_approval(store, name, fact_id, fp, "exclude", decided_by=AGENT, batch_id=str(batch_id))
                    done["excluded"].append(ordinal)
            decided = _decided(store, name, str(batch_id))
            done["left"] = [o for o, address, fp in items if (_fact_of(address, base), fp) not in decided]
    finally:
        store.close()
    return {"pair": name, "batch_id": str(batch_id), "purpose": purpose, **done}


def undo(name: str, batch_id: str, numbers=()) -> dict:
    """The owner takes back what was kept back in a batch (5.2: a decision may be withdrawn): with *numbers*, the
    `exclude` decisions of those items only; without, all of the batch's — the agent's and the owner's — and the rule
    its "never such" added, in one transaction. In a batch still open those facts are the owner's to answer now;
    after it was answered they wait again and come back in a later batch. Its `send` / `move` approvals stay
    (withdrawing one is not this command's). Answers counts; Refusal `bad_request` for numbers the batch does not
    have."""
    pair = _pair(name)
    held = _holding(pair, str(batch_id))
    if held is None:
        raise Refusal("unknown_batch")
    row, found = held
    store = endpoint._writer(Path(row["path"]), found["hrr_dim"], quarantine=found["role"] == bs.ROLE_RECEIVER)
    numbers = {int(n) for n in numbers}
    try:
        with store._lock, store._tx():
            if not numbers:
                kept = store._write("DELETE FROM bridge_approvals WHERE pair = ? AND batch_id = ? AND decision = "
                                    "'exclude'", (name, str(batch_id))).rowcount
                rules = store._write("DELETE FROM bridge_rules WHERE pair = ? AND from_batch = ?",
                                     (name, str(batch_id))).rowcount
            else:
                got = store._one("SELECT items FROM bridge_batches WHERE batch_id = ? AND pair = ?",
                                 (str(batch_id), name))
                items = json.loads(got["items"]) if got else []
                if not numbers <= {int(i[0]) for i in items}:
                    raise Refusal("bad_request")
                base, kept, rules = bs._meta(store, bs.STORE_ID_KEY), 0, 0
                for ordinal, address, fp in items:
                    fact_id = _fact_of(address, base)
                    if int(ordinal) in numbers and fact_id is not None:
                        kept += store._write("DELETE FROM bridge_approvals WHERE pair = ? AND batch_id = ? AND "
                                             "decision = 'exclude' AND fact_id = ? AND fingerprint = ?",
                                             (name, str(batch_id), fact_id, fp)).rowcount
    finally:
        store.close()
    return {"pair": name, "batch_id": str(batch_id), "excluded_lifted": kept, "rules_lifted": rules}


# -- the inbox: what the other side sent, and the owner's forget (12.1, 13) -------------------------------------------

INBOX_NOTICE = ("The texts of the inbox now enter the context of the model that runs this session (its provider) and "
                "the history of this session. Tell the person so, in their language, before the texts.")


def _inbox(name: str) -> tuple[dict, dict]:
    """(pair, row) of the pair's inbox: holomem's receiving store (one per pair, `<home>/bridge/<pair>/inbox.db`).
    Refusal `no_inbox` for a pair that only sends from this computer."""
    pair = _pair(name)
    rows = [s for s in pair["stores"] if s["side"] == "holomem" and s["role"] == "receiver"]
    if not rows:
        raise Refusal("no_inbox")
    return pair, rows[0]


def inbox(name: str) -> dict:
    """Read only: every fact the inbox holds — `id` (its number in the inbox, what `forget` takes), `text`, `arrived`
    (UTC, its first `add` / `link` receipt). A fact moved on into the main store is no longer here (13). The owner's
    own look at what the other side sent; nothing else reads the inbox (2.3)."""
    pair, row = _inbox(name)
    found = _probe(pair, row)
    facts = []
    if found is not None:
        store = endpoint._reader(Path(row["path"]))
        try:
            for fact_id, text in store.read("SELECT fact_id, content FROM facts ORDER BY fact_id"):
                facts.append({"id": int(fact_id), "text": text, "arrived": _arrived(store, name, int(fact_id))})
        finally:
            store.close()
    return {"pair": name, "store": row["label"], "facts": facts, "notice": INBOX_NOTICE,
            "forget_with": f"holomem bridge forget {name} ID [ID ...]"}


def forget(name: str, ids) -> dict:
    """The owner forgets inbox facts by their numbers (`inbox`): the store's own forget, its tombstone and the rewrite
    of its file; the next `sync` carries each forget to the side the fact came from (12.1). Answers numbers only:
    `forgotten`, `already` (forgotten before: the file rewrite is tried again), `moved` (moved on into the main store
    by a promote — nothing done here: it is forgotten in the main store, where the link now points, 13),
    `not_found`, and `file_rewrite_pending` (another process held the file: running the command again finishes it).
    Refusal `bad_request` without a number, `no_inbox` for a pair that only sends."""
    from ..engine.history import NotFound

    ids = sorted({int(i) for i in ids})
    if not ids:
        raise Refusal("bad_request")
    pair, row = _inbox(name)
    found = _probe(pair, row)
    done: dict = {"forgotten": [], "already": [], "moved": [], "not_found": [], "file_rewrite_pending": []}
    if found is None:
        done["not_found"] = ids
    else:
        store = endpoint._writer(Path(row["path"]), found["hrr_dim"], quarantine=True)
        try:
            for fact_id in ids:
                if bs._moved(store, fact_id):
                    done["moved"].append(fact_id)
                    continue
                try:
                    result = store.forget_fact(fact_id)
                except NotFound:
                    done["not_found"].append(fact_id)
                    continue
                done["already" if result.get("already") else "forgotten"].append(fact_id)
                if result.get("scrub") != "done":
                    done["file_rewrite_pending"].append(fact_id)
        finally:
            store.close()
    return {"pair": name, **done, "carried_by": f"holomem bridge sync {name}"}


def _parse_answer(words: list[str]) -> dict:
    """`all` | `all_but N…` | `none` | `never entity [NAME…]` | `never category [NAME…]` → resolve's arguments."""
    head, rest = words[0].replace("-", "_").lower(), words[1:]
    if head == "all_but":
        if not rest or not all(w.isdigit() for w in rest):
            raise Refusal("bad_request")
        return {"answer": head, "but": [int(w) for w in rest]}
    if head == "never":
        kind = rest[0].lower() if rest else None
        if kind not in ("entity", "category"):
            raise Refusal("bad_request")
        return {"answer": head, "never": kind, "value": " ".join(rest[1:]) or None}
    if head not in ANSWERS or rest:
        raise Refusal("bad_request")
    return {"answer": head}


def main(args) -> int:
    """`holomem bridge candidates|show|exclude|undo|resolve|inbox|forget`: JSON (or for candidates without --json, counts) on stdout as UTF-8
    bytes; a refusal is one line `pair <name>: <code>`, exit 2; a store that cannot be read or written just now, exit
    3. Never a message of an exception: it may quote a value."""
    out = sys.stdout.buffer
    try:
        if args.bridge_command == "candidates":
            found = candidates(args.pair)
            if args.json:
                text = json.dumps(found, ensure_ascii=False) + "\n"
            else:
                text = (f"pair {args.pair}: send {found['send']['pending']} waiting, "
                        f"move {found['move']['pending']} waiting ({found['move']['held']} held)\n")
        elif args.bridge_command == "show":
            text = json.dumps(show(args.pair, args.purpose), ensure_ascii=False, indent=1) + "\n"
        elif args.bridge_command == "exclude":
            text = json.dumps(exclude(args.pair, args.batch_id, args.numbers), ensure_ascii=False) + "\n"
        elif args.bridge_command == "undo":
            text = json.dumps(undo(args.pair, args.batch_id, args.numbers), ensure_ascii=False) + "\n"
        elif args.bridge_command == "inbox":
            text = json.dumps(inbox(args.pair), ensure_ascii=False, indent=1) + "\n"
        elif args.bridge_command == "forget":
            text = json.dumps(forget(args.pair, args.ids), ensure_ascii=False) + "\n"
        else:
            text = json.dumps(resolve(args.pair, args.batch_id, **_parse_answer(args.answer)), ensure_ascii=False) + "\n"
    except (PairError, Refusal) as refused:
        out.write(f"pair {args.pair}: {refused.code}\n".encode("utf-8"))
        return 2
    except (OSError, sqlite3.Error):
        out.write(f"pair {args.pair}: store_unavailable\n".encode("utf-8"))
        return 3
    out.write(text.encode("utf-8"))
    return 0
