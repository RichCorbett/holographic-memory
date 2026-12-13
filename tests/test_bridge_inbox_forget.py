"""The owner forgets a fact in the PC's inbox of a pair (docs/bridge.md 12.1, 13; T-FGT-10).

Requirement, in the owner's words (Anton, 14.12.2026, after the live test of 13-14.12): a fact the agent sent waits
in the PC's inbox, where no recall reads it and `memory_forget` does not reach it — "you have nothing to remove such a
fact with" — so add a command:
- `holomem bridge inbox <pair>` lists what the inbox holds: the number, the text, when it arrived;
- `holomem bridge forget <pair> N…` forgets those facts there, and the next `sync` carries the forget to the side the
  fact came from (12.1), so it is gone there too;
- a fact already moved on into the main store is not touched from the inbox: the answer says `moved` (it is forgotten
  in the main store, with `memory_forget`); a number the inbox does not have is `not_found`; nothing else is deleted;
- the answer of `forget` names numbers only, never a text (14);
- a pair with no inbox on this computer (it only sends) refuses: `no_inbox`.
"""
from __future__ import annotations

import json

import pytest

from bridge_world import PAIR, TEXT_A, TEXT_C, World, assert_absent
from test_bridge_approvals import Pc, _later, cli, home  # noqa: F401

pytest.importorskip("numpy")


def test_the_owner_forgets_an_inbox_fact_and_the_next_sync_forgets_it_where_it_came_from(home):  # noqa: F811
    from holomem.bridge import approvals

    w = World(home)
    a, b = w.linked(TEXT_A)
    c, d = w.linked(TEXT_C)
    listing = approvals.inbox(PAIR)
    assert [(f["id"], f["text"]) for f in listing["facts"]] == [(b, TEXT_A), (d, TEXT_C)]
    assert all(f["arrived"] for f in listing["facts"]) and "notice" in listing

    done = approvals.forget(PAIR, [b])
    assert done["forgotten"] == [b] and not (done["already"] or done["moved"] or done["not_found"])
    assert_absent(json.dumps(done, ensure_ascii=False).encode("utf-8"))
    assert w.head("inbox", b)["status"] == "forgotten"
    assert w.head("src", a)["status"] == "current", "nothing leaves the PC before the sync"

    report = w.sync()
    assert report.code == "ok", report.text()
    assert w.head("src", a)["status"] == "forgotten" and w.text_of("src", a) is None
    assert w.head("src", c)["status"] == "current" and w.head("inbox", d)["status"] == "current"
    again = w.sync()
    assert again.code == "ok" and "0 operations" in again.text(), again.text()
    assert [f["id"] for f in approvals.inbox(PAIR)["facts"]] == [d]
    w.assert_clean()


def test_forget_answers_each_number_and_deletes_nothing_else(home):  # noqa: F811
    from holomem.bridge import approvals

    w = World(home)
    _a, b = w.linked(TEXT_A)
    _c, d = w.linked(TEXT_C)
    assert approvals.forget(PAIR, [b])["forgotten"] == [b]
    done = approvals.forget(PAIR, [b, 999])
    assert (done["forgotten"], done["already"], done["not_found"]) == ([], [b], [999])
    assert w.head("inbox", d)["status"] == "current" and w.text_of("inbox", d) == TEXT_C
    with pytest.raises(approvals.Refusal) as refused:
        approvals.forget(PAIR, [])
    assert refused.value.code == "bad_request"


def test_a_fact_moved_into_the_main_store_is_not_forgotten_from_the_inbox(home):  # noqa: F811
    from holomem.bridge import approvals

    w = World(home, main=True)
    _a, b = w.linked(TEXT_A)
    shown = approvals.show(PAIR, "move", now=_later(8))
    approvals.resolve(PAIR, shown["batch_id"], "all")
    assert w.sync().code == "ok"
    main = [r["content"] for r in w.rows("main", "SELECT content FROM facts")]
    assert main == [TEXT_A]

    done = approvals.forget(PAIR, [b])
    assert (done["moved"], done["forgotten"], done["already"]) == ([b], [], [])
    assert [r["content"] for r in w.rows("main", "SELECT content FROM facts")] == main, "the main copy stays"
    assert approvals.inbox(PAIR)["facts"] == []


def test_a_pair_that_only_sends_has_no_inbox(home):  # noqa: F811
    from holomem.bridge import approvals

    Pc(home)  # holomem -> hermes: the receiver is the other side's
    for call in (lambda: approvals.inbox(PAIR), lambda: approvals.forget(PAIR, [1])):
        with pytest.raises(approvals.Refusal) as refused:
            call()
        assert refused.value.code == "no_inbox"
    code, out, _err = cli("forget", PAIR, "1")
    assert (code, out) == (2, f"pair {PAIR}: no_inbox\n".encode())


def test_inbox_and_forget_from_the_command_line(home):  # noqa: F811
    w = World(home)
    a, b = w.linked(TEXT_A)
    code, out, err = cli("inbox", PAIR)
    assert code == 0, err
    listed = json.loads(out.decode("utf-8"))
    assert [(f["id"], f["text"]) for f in listed["facts"]] == [(b, TEXT_A)]
    assert f"holomem bridge forget {PAIR}" in listed["forget_with"]

    code, out, err = cli("forget", PAIR, str(b))
    assert code == 0, err
    assert json.loads(out.decode("utf-8"))["forgotten"] == [b]
    assert_absent(out)
    assert w.head("inbox", b)["status"] == "forgotten"
    code, _out, _err = cli("forget", PAIR)
    assert code == 2, "a number is required"


def test_a_file_rewrite_another_process_blocked_is_named_and_finished_by_running_again(home, monkeypatch):  # noqa: F811
    from holomem.bridge import approvals
    from holomem.engine.history import HistoryMixin

    w = World(home)
    _a, b = w.linked(TEXT_A)
    real = HistoryMixin.scrub
    monkeypatch.setattr(HistoryMixin, "scrub", lambda self: False)  # the file is held: Windows, another reader
    done = approvals.forget(PAIR, [b])
    assert (done["forgotten"], done["file_rewrite_pending"]) == ([b], [b])
    monkeypatch.setattr(HistoryMixin, "scrub", real)
    again = approvals.forget(PAIR, [b])
    assert (again["already"], again["file_rewrite_pending"]) == ([b], [])
